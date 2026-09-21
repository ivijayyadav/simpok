from std.math import ceildiv, sqrt
from std.memory import unsafe_memcpy
from std.memory.alloc import alloc, Layout
from std.sys import has_accelerator, size_of
from std.sys.info import has_apple_gpu_accelerator
from std.gpu import global_idx
from max.gpu.host import DeviceContext
from layout import TileTensor, TensorLayout, row_major

from ._utils import gaussian, TPB, DEVICE_GPU, DEVICE_CPU


def _mu[dt: DType](
    c: Scalar[dt],
    xp: Scalar[dt],
    xm: Scalar[dt],
    yp: Scalar[dt],
    ym: Scalar[dt],
    inv_dx2: Scalar[dt],
) -> Scalar[dt]:
    return -c + c * c * c - (xp + xm + yp + ym - 4.0 * c) * inv_dx2


def _divnoise[dt: DType](
    nx: Int, i: Int, j: Int, im: Int, jm: Int, seed: UInt64, step: UInt64
) -> Scalar[dt]:
    var here = UInt64(2 * (i * nx + j))
    return (
        gaussian[dt](seed, step, here)
        - gaussian[dt](seed, step, UInt64(2 * (i * nx + jm)))
        + gaussian[dt](seed, step, here + 1)
        - gaussian[dt](seed, step, UInt64(2 * (im * nx + j) + 1))
    )


def _mu_kernel[dt: DType, LT: TensorLayout](
    psi: TileTensor[dt, LT, MutAnyOrigin],
    mu: TileTensor[dt, LT, MutAnyOrigin],
    ny: Int32,
    nx: Int32,
    inv_dx2: Scalar[dt],
):
    comptime assert psi.flat_rank == 2, "field must be 2d"
    comptime assert mu.flat_rank == 2, "field must be 2d"
    var ry = Int(ny)
    var rx = Int(nx)
    var j = Int(global_idx.x)
    var i = Int(global_idx.y)
    if i >= ry or j >= rx:
        return

    var ip = i + 1 if i + 1 < ry else 0
    var im = i - 1 if i > 0 else ry - 1
    var jp = j + 1 if j + 1 < rx else 0
    var jm = j - 1 if j > 0 else rx - 1

    mu[i, j] = rebind[mu.ElementType](
        _mu[dt](
            rebind[Scalar[dt]](psi[i, j]),
            rebind[Scalar[dt]](psi[ip, j]),
            rebind[Scalar[dt]](psi[im, j]),
            rebind[Scalar[dt]](psi[i, jp]),
            rebind[Scalar[dt]](psi[i, jm]),
            inv_dx2,
        )
    )


def _step_kernel[dt: DType, LT: TensorLayout](
    psi: TileTensor[dt, LT, MutAnyOrigin],
    mu: TileTensor[dt, LT, MutAnyOrigin],
    nxt: TileTensor[dt, LT, MutAnyOrigin],
    ny: Int32,
    nx: Int32,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step: UInt64,
):
    comptime assert psi.flat_rank == 2, "field must be 2d"
    comptime assert nxt.flat_rank == 2, "field must be 2d"
    var ry = Int(ny)
    var rx = Int(nx)
    var j = Int(global_idx.x)
    var i = Int(global_idx.y)
    if i >= ry or j >= rx:
        return

    var ip = i + 1 if i + 1 < ry else 0
    var im = i - 1 if i > 0 else ry - 1
    var jp = j + 1 if j + 1 < rx else 0
    var jm = j - 1 if j > 0 else rx - 1

    var mc = rebind[Scalar[dt]](mu[i, j])
    var v = rebind[Scalar[dt]](psi[i, j]) + step_dt * (
        rebind[Scalar[dt]](mu[ip, j])
        + rebind[Scalar[dt]](mu[im, j])
        + rebind[Scalar[dt]](mu[i, jp])
        + rebind[Scalar[dt]](mu[i, jm])
        - 4.0 * mc
    ) * inv_dx2
    if noise_amp != 0.0:
        v += noise_amp * _divnoise[dt](rx, i, j, im, jm, seed, step)
    nxt[i, j] = rebind[nxt.ElementType](v)


def _mu_cpu[dt: DType](
    psi: Pointer[Scalar[dt], MutAnyOrigin],
    mu: Pointer[Scalar[dt], MutAnyOrigin],
    ny: Int,
    nx: Int,
    inv_dx2: Scalar[dt],
):
    for i in range(ny):
        var ip = i + 1 if i + 1 < ny else 0
        var im = i - 1 if i > 0 else ny - 1
        for j in range(nx):
            var jp = j + 1 if j + 1 < nx else 0
            var jm = j - 1 if j > 0 else nx - 1
            mu[unsafe_offset=i * nx + j] = _mu[dt](
                psi[unsafe_offset=i * nx + j],
                psi[unsafe_offset=ip * nx + j],
                psi[unsafe_offset=im * nx + j],
                psi[unsafe_offset=i * nx + jp],
                psi[unsafe_offset=i * nx + jm],
                inv_dx2,
            )


def _step_cpu[dt: DType](
    psi: Pointer[Scalar[dt], MutAnyOrigin],
    mu: Pointer[Scalar[dt], MutAnyOrigin],
    nxt: Pointer[Scalar[dt], MutAnyOrigin],
    ny: Int,
    nx: Int,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step: UInt64,
):
    for i in range(ny):
        var ip = i + 1 if i + 1 < ny else 0
        var im = i - 1 if i > 0 else ny - 1
        for j in range(nx):
            var jp = j + 1 if j + 1 < nx else 0
            var jm = j - 1 if j > 0 else nx - 1
            var mc = mu[unsafe_offset=i * nx + j]
            var v = psi[unsafe_offset=i * nx + j] + step_dt * (
                mu[unsafe_offset=ip * nx + j]
                + mu[unsafe_offset=im * nx + j]
                + mu[unsafe_offset=i * nx + jp]
                + mu[unsafe_offset=i * nx + jm]
                - 4.0 * mc
            ) * inv_dx2
            if noise_amp != 0.0:
                v += noise_amp * _divnoise[dt](nx, i, j, im, jm, seed, step)
            nxt[unsafe_offset=i * nx + j] = v


def _run_cpu[dt: DType](
    field: Pointer[Scalar[dt], MutAnyOrigin],
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step0: Int,
) raises -> String:
    comptime esize = size_of[Scalar[dt]]()
    var size = ny * nx
    var owned_a = alloc(Layout[Scalar[dt]](count=size)).into_managed()
    var owned_b = alloc(Layout[Scalar[dt]](count=size)).into_managed()
    var owned_m = alloc(Layout[Scalar[dt]](count=size)).into_managed()
    var a = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=Int(owned_a.unsafe_ptr())
    )
    var b = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=Int(owned_b.unsafe_ptr())
    )
    var m = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=Int(owned_m.unsafe_ptr())
    )
    unsafe_memcpy(dest=a, src=field, count=size)

    var k = 0
    for s in range(1, nsteps + 1):
        _mu_cpu[dt](a, m, ny, nx, inv_dx2)
        _step_cpu[dt](
            a, m, b, ny, nx, step_dt, inv_dx2, noise_amp, seed,
            UInt64(step0 + s - 1),
        )
        swap(a, b)
        if s % nevery == 0:
            var dst = Pointer[Scalar[dt], MutAnyOrigin](
                unsafe_from_address=snaps_addr + k * size * esize
            )
            unsafe_memcpy(dest=dst, src=a, count=size)
            k += 1

    unsafe_memcpy(dest=field, src=a, count=size)
    _ = owned_a^
    _ = owned_b^
    _ = owned_m^
    return String("cpu")


def _run_gpu[dt: DType](
    field: Pointer[Scalar[dt], MutAnyOrigin],
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step0: Int,
) raises -> String:
    comptime esize = size_of[Scalar[dt]]()
    var size = ny * nx
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[dt](size)
    var b = ctx.enqueue_create_buffer[dt](size)
    var m = ctx.enqueue_create_buffer[dt](size)
    ctx.enqueue_copy(dst_buf=a, src_ptr=field)

    var layout = row_major(ny, nx)
    comptime mkern = _mu_kernel[dt, type_of(layout)]
    comptime skern = _step_kernel[dt, type_of(layout)]
    var grid = (ceildiv(nx, TPB), ceildiv(ny, TPB))

    var k = 0
    for s in range(1, nsteps + 1):
        ctx.enqueue_function[mkern](
            TileTensor(a, layout),
            TileTensor(m, layout),
            Int32(ny),
            Int32(nx),
            inv_dx2,
            grid_dim=grid,
            block_dim=(TPB, TPB),
        )
        ctx.enqueue_function[skern](
            TileTensor(a, layout),
            TileTensor(m, layout),
            TileTensor(b, layout),
            Int32(ny),
            Int32(nx),
            step_dt,
            inv_dx2,
            noise_amp,
            seed,
            UInt64(step0 + s - 1),
            grid_dim=grid,
            block_dim=(TPB, TPB),
        )
        swap(a, b)
        if s % nevery == 0:
            var dst = Pointer[Scalar[dt], MutAnyOrigin](
                unsafe_from_address=snaps_addr + k * size * esize
            )
            ctx.enqueue_copy(dst_ptr=dst, src_buf=a)
            k += 1

    ctx.enqueue_copy(dst_ptr=field, src_buf=a)
    ctx.synchronize()
    return String("gpu")


def _dispatch[dt: DType](
    field_addr: Int,
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Float64,
    dx: Float64,
    eps: Float64,
    seed: Int,
    step0: Int,
    device: Int,
) raises -> String:
    var field = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=field_addr
    )
    var inv_dx2 = 1.0 / (dx * dx)
    var amp = sqrt(2.0 * eps * step_dt) * inv_dx2 if eps > 0.0 else 0.0
    var sdt = Scalar[dt](step_dt)
    var sidx = Scalar[dt](inv_dx2)
    var samp = Scalar[dt](amp)
    var useed = UInt64(seed)

    comptime no_f64_on_gpu = (
        has_apple_gpu_accelerator() and dt == DType.float64
    )

    comptime if not has_accelerator():
        if device == DEVICE_GPU:
            raise Error(
                "device='gpu' requested but this build has no supported"
                " GPU"
            )
        return _run_cpu[dt](
            field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, samp, useed,
            step0,
        )
    else:
        comptime if no_f64_on_gpu:
            if device == DEVICE_GPU:
                raise Error(
                    "device='gpu' requested but this GPU has no float64"
                    " support (use dtype=float32)"
                )
            return _run_cpu[dt](
                field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, samp,
                useed, step0,
            )
        else:
            if device == DEVICE_CPU:
                return _run_cpu[dt](
                    field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, samp,
                    useed, step0,
                )
            if DeviceContext.number_of_devices() == 0:
                if device == DEVICE_GPU:
                    raise Error(
                        "device='gpu' requested but no GPU was detected"
                        " at runtime"
                    )
                return _run_cpu[dt](
                    field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, samp,
                    useed, step0,
                )
            return _run_gpu[dt](
                field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, samp,
                useed, step0,
            )


def run_chc(
    field_addr: Int,
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Float64,
    dx: Float64,
    eps: Float64,
    seed: Int,
    step0: Int,
    single: Bool,
    device: Int,
) raises -> String:
    if single:
        return _dispatch[DType.float32](
            field_addr, snaps_addr, ny, nx, nsteps, nevery, step_dt, dx, eps,
            seed, step0, device,
        )
    return _dispatch[DType.float64](
        field_addr, snaps_addr, ny, nx, nsteps, nevery, step_dt, dx, eps, seed,
        step0, device,
    )
