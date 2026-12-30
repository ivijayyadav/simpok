from std.math import ceildiv, sqrt
from std.memory import unsafe_memcpy
from std.memory.alloc import alloc, Layout
from std.sys import has_accelerator, size_of
from std.sys.info import simd_width_of
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.host.info import default_accelerator
from layout import TileTensor, TensorLayout, row_major

from ._utils import gaussian, TPB, DEVICE_GPU, DEVICE_CPU


def _update[dt: DType, w: Int](
    c: SIMD[dt, w],
    up: SIMD[dt, w],
    dn: SIMD[dt, w],
    lf: SIMD[dt, w],
    rt: SIMD[dt, w],
    step_dt: SIMD[dt, w],
    inv_dx2: SIMD[dt, w],
    h: SIMD[dt, w],
) -> SIMD[dt, w]:
    var lap = (up + dn + lf + rt - 4.0 * c) * inv_dx2
    return c + step_dt * (c - c * c * c + h + lap)


def _step_kernel[dt: DType, LT: TensorLayout](
    psi: TileTensor[dt, LT, MutAnyOrigin],
    nxt: TileTensor[dt, LT, MutAnyOrigin],
    ny: Int32,
    nx: Int32,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    h: Scalar[dt],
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

    var v = _update[dt, 1](
        rebind[Scalar[dt]](psi[i, j]),
        rebind[Scalar[dt]](psi[ip, j]),
        rebind[Scalar[dt]](psi[im, j]),
        rebind[Scalar[dt]](psi[i, jp]),
        rebind[Scalar[dt]](psi[i, jm]),
        step_dt,
        inv_dx2,
        h,
    )
    if noise_amp != 0.0:
        v += noise_amp * gaussian[dt](seed, step, UInt64(i * rx + j))
    nxt[i, j] = rebind[nxt.ElementType](v)


def _step_cpu[dt: DType](
    psi: Pointer[Scalar[dt], MutAnyOrigin],
    nxt: Pointer[Scalar[dt], MutAnyOrigin],
    ny: Int,
    nx: Int,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    h: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step: UInt64,
):
    comptime W = simd_width_of[Scalar[dt]]()
    var vdt = SIMD[dt, W](step_dt)
    var vidx = SIMD[dt, W](inv_dx2)
    var vh = SIMD[dt, W](h)
    for i in range(ny):
        var ip = i + 1 if i + 1 < ny else 0
        var im = i - 1 if i > 0 else ny - 1
        var r = i * nx
        var rp = ip * nx
        var rm = im * nx
        var e = nx - 1

        nxt[unsafe_offset=r] = _update[dt, 1](
            psi[unsafe_offset=r],
            psi[unsafe_offset=rp],
            psi[unsafe_offset=rm],
            psi[unsafe_offset=r + 1],
            psi[unsafe_offset=r + e],
            step_dt,
            inv_dx2,
            h,
        )
        nxt[unsafe_offset=r + e] = _update[dt, 1](
            psi[unsafe_offset=r + e],
            psi[unsafe_offset=rp + e],
            psi[unsafe_offset=rm + e],
            psi[unsafe_offset=r],
            psi[unsafe_offset=r + e - 1],
            step_dt,
            inv_dx2,
            h,
        )

        var j = 1
        while j + W <= e:
            nxt.unsafe_store[width=W](
                r + j,
                _update[dt, W](
                    psi.unsafe_load[width=W](r + j),
                    psi.unsafe_load[width=W](rp + j),
                    psi.unsafe_load[width=W](rm + j),
                    psi.unsafe_load[width=W](r + j + 1),
                    psi.unsafe_load[width=W](r + j - 1),
                    vdt,
                    vidx,
                    vh,
                ),
            )
            j += W
        while j < e:
            nxt[unsafe_offset=r + j] = _update[dt, 1](
                psi[unsafe_offset=r + j],
                psi[unsafe_offset=rp + j],
                psi[unsafe_offset=rm + j],
                psi[unsafe_offset=r + j + 1],
                psi[unsafe_offset=r + j - 1],
                step_dt,
                inv_dx2,
                h,
            )
            j += 1

        if noise_amp != 0.0:
            for k in range(nx):
                nxt[unsafe_offset=r + k] += noise_amp * gaussian[dt](
                    seed, step, UInt64(r + k)
                )


def _run_cpu[dt: DType](
    field: Pointer[Scalar[dt], MutAnyOrigin],
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Scalar[dt],
    inv_dx2: Scalar[dt],
    h: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step0: Int,
) raises -> String:
    comptime esize = size_of[Scalar[dt]]()
    var size = ny * nx
    var owned_a = alloc(Layout[Scalar[dt]](length=size)).into_managed()
    var owned_b = alloc(Layout[Scalar[dt]](length=size)).into_managed()
    var a = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=Int(owned_a.unsafe_ptr())
    )
    var b = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=Int(owned_b.unsafe_ptr())
    )
    unsafe_memcpy(dest=a, src=field, count=size)

    var k = 0
    for s in range(1, nsteps + 1):
        _step_cpu[dt](
            a, b, ny, nx, step_dt, inv_dx2, h, noise_amp, seed,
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
    h: Scalar[dt],
    noise_amp: Scalar[dt],
    seed: UInt64,
    step0: Int,
) raises -> String:
    comptime esize = size_of[Scalar[dt]]()
    var size = ny * nx
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[dt](size)
    var b = ctx.enqueue_create_buffer[dt](size)
    ctx.enqueue_copy(dst_buf=a, src_ptr=field)

    var layout = row_major(ny, nx)
    comptime kern = _step_kernel[dt, type_of(layout)]
    var grid = (ceildiv(nx, TPB), ceildiv(ny, TPB))

    var k = 0
    for s in range(1, nsteps + 1):
        ctx.enqueue_function[kern](
            TileTensor(a, layout),
            TileTensor(b, layout),
            Int32(ny),
            Int32(nx),
            step_dt,
            inv_dx2,
            h,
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
    h: Float64,
    eps: Float64,
    seed: Int,
    step0: Int,
    device: Int,
) raises -> String:
    var field = Pointer[Scalar[dt], MutAnyOrigin](
        unsafe_from_address=field_addr
    )
    var inv_dx2 = 1.0 / (dx * dx)
    var amp = sqrt(2.0 * eps * step_dt * inv_dx2) if eps > 0.0 else 0.0
    var sdt = Scalar[dt](step_dt)
    var sidx = Scalar[dt](inv_dx2)
    var sh = Scalar[dt](h)
    var samp = Scalar[dt](amp)
    var useed = UInt64(seed)

    comptime no_f64_on_gpu = (
        default_accelerator().is_apple_gpu() and dt == DType.float64
    )

    comptime if not has_accelerator():
        if device == DEVICE_GPU:
            raise Error(
                "device='gpu' requested but this build has no supported"
                " GPU"
            )
        return _run_cpu[dt](
            field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, sh,
            samp, useed, step0,
        )
    else:
        comptime if no_f64_on_gpu:
            if device == DEVICE_GPU:
                raise Error(
                    "device='gpu' requested but this GPU has no float64"
                    " support (use dtype=float32)"
                )
            return _run_cpu[dt](
                field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, sh,
                samp, useed, step0,
            )
        else:
            if device == DEVICE_CPU:
                return _run_cpu[dt](
                    field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, sh,
                    samp, useed, step0,
                )
            if DeviceContext.number_of_devices() == 0:
                if device == DEVICE_GPU:
                    raise Error(
                        "device='gpu' requested but no GPU was detected"
                        " at runtime"
                    )
                return _run_cpu[dt](
                    field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, sh,
                    samp, useed, step0,
                )
            return _run_gpu[dt](
                field, snaps_addr, ny, nx, nsteps, nevery, sdt, sidx, sh,
                samp, useed, step0,
            )


def run_tdgl(
    field_addr: Int,
    snaps_addr: Int,
    ny: Int,
    nx: Int,
    nsteps: Int,
    nevery: Int,
    step_dt: Float64,
    dx: Float64,
    h: Float64,
    eps: Float64,
    seed: Int,
    step0: Int,
    single: Bool,
    device: Int,
) raises -> String:
    if single:
        return _dispatch[DType.float32](
            field_addr, snaps_addr, ny, nx, nsteps, nevery, step_dt, dx, h,
            eps, seed, step0, device,
        )
    return _dispatch[DType.float64](
        field_addr, snaps_addr, ny, nx, nsteps, nevery, step_dt, dx, h,
        eps, seed, step0, device,
    )
