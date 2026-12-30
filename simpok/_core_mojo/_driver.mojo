"""Runs a model on the CPU or GPU.

One time step:
1. compute mu from the field (Model B only)
2. compute the new field and add noise
3. swap the old and new fields
4. save a snapshot every `nevery` steps
"""

from std.math import ceildiv, sqrt
from std.memory import unsafe_memcpy
from std.sys import has_accelerator
from std.sys.info import simd_width_of
from max.algorithm import parallelize
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.host.info import default_accelerator
from layout import (
    ImmTileTensor, MutTileTensor, TensorLayout, TileTensor, row_major
)

from ._models import Model
from ._types import Device, Pass, Rows, Run, Site, Stencil

comptime TPB = 16


def _apply[M: Model, //, sweep: Pass, w: Int](
    model: M,
    c: SIMD[M.dt, w],
    s: Stencil[M.dt, w],
    v: SIMD[M.dt, w],
) -> SIMD[M.dt, w]:
    comptime if sweep == .mu:
        return model.mu(s, v)
    else:
        return model.step(c, s)


def _beyond_last[M: Model, //, sweep: Pass, w: Int](
    model: M, c: SIMD[M.dt, w]
) -> SIMD[M.dt, w]:
    comptime if sweep == .mu:
        return model.wall(c)
    else:
        return c


def _gather[M: Model, L: TensorLayout, //, sweep: Pass](
    model: M, src: ImmTileTensor[M.dt, L, _], ny: Int, nx: Int, i: Int, j: Int
) -> Stencil[M.dt, 1]:
    comptime assert src.flat_rank == 2, "field must be 2d"
    var ip = i + 1 if i + 1 < ny else 0
    var im = i - 1 if i > 0 else ny - 1
    var jp = j + 1 if j + 1 < nx else 0
    var jm = j - 1 if j > 0 else nx - 1
    var c = src.load[1]((i, j))
    var s = Stencil[M.dt, 1](
        c,
        src.load[1]((ip, j)),
        src.load[1]((im, j)),
        src.load[1]((i, jp)),
        src.load[1]((i, jm)),
    )
    comptime if M.rows == .wall:
        if i == 0:
            s.im = c
        if i == ny - 1:
            s.ip = _beyond_last[sweep, 1](model, c)
    return s


def _mu_kernel[M: Model, L: TensorLayout, LV: TensorLayout](
    psi: ImmTileTensor[M.dt, L, ImmUnsafeUntrackedOrigin],
    mu: MutTileTensor[M.dt, L, MutUnsafeUntrackedOrigin],
    pot: ImmTileTensor[M.dt, LV, ImmUnsafeUntrackedOrigin],
    model: M,
    ny: Int32,
    nx: Int32,
):
    comptime assert mu.flat_rank == 2, "field must be 2d"
    comptime assert pot.flat_rank == 1, "potential must be 1d"
    var j = Int(global_idx.x)
    var i = Int(global_idx.y)
    if i >= Int(ny) or j >= Int(nx):
        return

    var v = Scalar[M.dt](0)
    comptime if M.rows == .wall:
        v = pot.load[1]((i,))
    var s = _gather[.mu](model, psi, Int(ny), Int(nx), i, j)
    mu.store((i, j), model.mu[1](s, v))


def _step_kernel[M: Model, L: TensorLayout](
    psi: ImmTileTensor[M.dt, L, ImmUnsafeUntrackedOrigin],
    src: ImmTileTensor[M.dt, L, ImmUnsafeUntrackedOrigin],
    nxt: MutTileTensor[M.dt, L, MutUnsafeUntrackedOrigin],
    model: M,
    ny: Int32,
    nx: Int32,
    amp: Scalar[M.dt],
    seed: UInt64,
    step: UInt64,
):
    comptime assert psi.flat_rank == 2, "field must be 2d"
    comptime assert nxt.flat_rank == 2, "field must be 2d"
    var j = Int(global_idx.x)
    var i = Int(global_idx.y)
    if i >= Int(ny) or j >= Int(nx):
        return

    var s = _gather[.step](model, src, Int(ny), Int(nx), i, j)
    var v = model.step[1](psi.load[1]((i, j)), s)
    if amp != 0.0:
        v += amp * model.noise(Site(Int(ny), Int(nx), i, j), seed, step)
    nxt.store((i, j), v)


def _rows_cpu[M: Model, //, sweep: Pass](
    first: Int,
    end: Int,
    model: M,
    psi: ImmPointer[Scalar[M.dt], _],
    src: ImmPointer[Scalar[M.dt], _],
    dst: MutPointer[Scalar[M.dt], _],
    pot: ImmPointer[Scalar[M.dt], _],
    ny: Int,
    nx: Int,
    amp: Scalar[M.dt],
    seed: UInt64,
    step: UInt64,
):
    comptime W = simd_width_of[Scalar[M.dt]]()
    var e = nx - 1
    for i in range(first, end):
        var r = i * nx
        var rp = (i + 1 if i + 1 < ny else 0) * nx
        var rm = (i - 1 if i > 0 else ny - 1) * nx
        var v = pot[unsafe_offset=i]

        def cell[w: Int](j: Int, jp: Int, jm: Int) {imm}:
            var c = src.unsafe_load[width=w](r + j)
            var s = Stencil[M.dt, w](
                c,
                src.unsafe_load[width=w](rp + j),
                src.unsafe_load[width=w](rm + j),
                src.unsafe_load[width=w](r + jp),
                src.unsafe_load[width=w](r + jm),
            )
            comptime if M.rows == .wall:
                if i == 0:
                    s.im = c
                if i == ny - 1:
                    s.ip = _beyond_last[sweep, w](model, c)
            dst.unsafe_store[width=w](
                r + j,
                _apply[sweep, w](
                    model,
                    psi.unsafe_load[width=w](r + j),
                    s,
                    SIMD[M.dt, w](v),
                ),
            )

        # The first and last columns are separate because they wrap around.
        cell[1](0, 1, e)
        cell[1](e, 0, e - 1)
        var j = 1
        while j + W <= e:
            cell[W](j, j + 1, j - 1)
            j += W
        while j < e:
            cell[1](j, j + 1, j - 1)
            j += 1

        comptime if sweep == .step:
            if amp != 0.0:
                for k in range(nx):
                    dst[unsafe_offset=r + k] += amp * model.noise(
                        Site(ny, nx, i, k), seed, step
                    )


def _sweep_cpu[M: Model, //, sweep: Pass](
    model: M,
    psi: ImmPointer[Scalar[M.dt], _],
    src: ImmPointer[Scalar[M.dt], _],
    dst: MutPointer[Scalar[M.dt], _],
    pot: ImmPointer[Scalar[M.dt], _],
    run: Run,
    amp: Scalar[M.dt],
    step: UInt64,
):
    var threads = min(run.threads, run.ny)

    # Each thread writes only its own rows, so no locking is needed.
    def block(k: Int) {imm}:
        _rows_cpu[sweep](
            k * run.ny // threads, (k + 1) * run.ny // threads,
            model, psi, src, dst, pot, run.ny, run.nx, amp, run.seed, step,
        )

    if threads == 1:
        block(0)
    else:
        parallelize(block, threads, threads)


def _run_cpu[M: Model](
    model: M,
    run: Run,
    amp: Scalar[M.dt],
    field: MutPointer[Scalar[M.dt], _],
    pot: List[Scalar[M.dt]],
    snaps: MutPointer[Scalar[M.dt], _],
):
    var size = run.ny * run.nx
    var a = List[Scalar[M.dt]](length=size, fill=0)
    var b = List[Scalar[M.dt]](length=size, fill=0)
    var m = List[Scalar[M.dt]](length=size if M.conserved else 0, fill=0)
    unsafe_memcpy(dest=a.unsafe_ptr(), src=field, count=size)

    for s in range(1, run.nsteps + 1):
        var step = UInt64(run.step0 + s - 1)
        comptime if M.conserved:
            _sweep_cpu[.mu](
                model, a.unsafe_ptr(), a.unsafe_ptr(), m.unsafe_ptr(),
                pot.unsafe_ptr(), run, amp, step,
            )
            _sweep_cpu[.step](
                model, a.unsafe_ptr(), m.unsafe_ptr(), b.unsafe_ptr(),
                pot.unsafe_ptr(), run, amp, step,
            )
        else:
            _sweep_cpu[.step](
                model, a.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(),
                pot.unsafe_ptr(), run, amp, step,
            )
        swap(a, b)
        if s % run.nevery == 0:
            unsafe_memcpy(
                dest=snaps.unsafe_offset((s // run.nevery - 1) * size),
                src=a.unsafe_ptr(),
                count=size,
            )

    unsafe_memcpy(dest=field, src=a.unsafe_ptr(), count=size)


def _run_gpu[M: Model](
    model: M,
    run: Run,
    amp: Scalar[M.dt],
    field: MutPointer[Scalar[M.dt], _],
    pot: List[Scalar[M.dt]],
    snaps: MutPointer[Scalar[M.dt], _],
) raises:
    var size = run.ny * run.nx
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[M.dt](size)
    var b = ctx.enqueue_create_buffer[M.dt](size)
    var m = ctx.enqueue_create_buffer[M.dt](size if M.conserved else 1)
    var v = ctx.enqueue_create_buffer[M.dt](run.ny)
    ctx.enqueue_copy(dst_buf=a, src_ptr=field)
    ctx.enqueue_copy(dst_buf=v, src_ptr=pot.unsafe_ptr())

    var layout = row_major(run.ny, run.nx)
    var vlayout = row_major(run.ny)
    comptime mkern = _mu_kernel[M, type_of(layout), type_of(vlayout)]
    comptime skern = _step_kernel[M, type_of(layout)]
    var grid = (ceildiv(run.nx, TPB), ceildiv(run.ny, TPB))
    var ny = Int32(run.ny)
    var nx = Int32(run.nx)

    for s in range(1, run.nsteps + 1):
        var step = UInt64(run.step0 + s - 1)
        var psi = TileTensor(a, layout).as_imm()
        var nxt = TileTensor(b, layout)
        var vt = TileTensor(v, vlayout).as_imm()
        comptime if M.conserved:
            var mu = TileTensor(m, layout)
            ctx.enqueue_function[mkern](
                psi, mu, vt, model, ny, nx,
                grid_dim=grid, block_dim=(TPB, TPB),
            )
            ctx.enqueue_function[skern](
                psi, mu.as_imm(), nxt, model, ny, nx, amp, run.seed, step,
                grid_dim=grid, block_dim=(TPB, TPB),
            )
        else:
            ctx.enqueue_function[skern](
                psi, psi, nxt, model, ny, nx, amp, run.seed, step,
                grid_dim=grid, block_dim=(TPB, TPB),
            )
        swap(a, b)
        if s % run.nevery == 0:
            ctx.enqueue_copy(
                dst_ptr=snaps.unsafe_offset((s // run.nevery - 1) * size),
                src_buf=a,
            )

    ctx.enqueue_copy(dst_ptr=field, src_buf=a)
    ctx.synchronize()


def solve[M: Model](
    model: M, run: Run, field_addr: Int, snaps_addr: Int, pot_addr: Int = 0
) raises -> String:
    """Updates the field in place and returns "cpu" or "gpu".

    The addresses point to NumPy arrays with dtype `M.dt`. `pot_addr` is
    needed only for `Rows.wall`.
    """
    # SAFETY: Python keeps these arrays alive until this function returns.
    var field = MutPointer[Scalar[M.dt], MutUnsafeUntrackedOrigin](
        unsafe_from_address=field_addr
    )
    var snaps = MutPointer[Scalar[M.dt], MutUnsafeUntrackedOrigin](
        unsafe_from_address=snaps_addr
    )
    var pot = List[Scalar[M.dt]](length=run.ny, fill=0)
    comptime if M.rows == .wall:
        unsafe_memcpy(
            dest=pot.unsafe_ptr(),
            src=ImmPointer[Scalar[M.dt], ImmUnsafeUntrackedOrigin](
                unsafe_from_address=pot_addr
            ),
            count=run.ny,
        )

    var inv_dx2 = 1.0 / (run.dx * run.dx)
    var amp64 = 0.0
    if run.eps > 0.0:
        # Model B noise is the divergence of a flux, which adds a factor 1/dx.
        comptime if M.conserved:
            amp64 = sqrt(2.0 * run.eps * run.step_dt) * inv_dx2
        else:
            amp64 = sqrt(2.0 * run.eps * run.step_dt * inv_dx2)
    var amp = Scalar[M.dt](amp64)

    var missing: String
    comptime if not has_accelerator():
        missing = "this build has no supported GPU"
    elif default_accelerator().is_apple_gpu() and M.dt == DType.float64:
        missing = "this GPU has no float64 support (use dtype=float32)"
    else:
        if run.device != .cpu and DeviceContext.number_of_devices() > 0:
            _run_gpu(model, run, amp, field, pot, snaps)
            return "gpu"
        missing = "no GPU was detected at runtime"

    if run.device == .gpu:
        raise Error("device='gpu' requested but ", missing)
    _run_cpu(model, run, amp, field, pot, snaps)
    return "cpu"
