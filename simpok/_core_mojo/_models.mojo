"""The equations of each solver."""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer

from ._types import Rows, Site, Stencil
from ._utils import gaussian


trait Model(DevicePassable, TrivialRegisterPassable):
    comptime dt: DType

    comptime conserved: Bool
    """True for Model B (CHC, SDSD), False for Model A (TDGL)."""

    comptime rows: Rows

    def mu[w: Int](
        self, s: Stencil[Self.dt, w], v: SIMD[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        """Chemical potential. `v` is the external potential of the row."""
        return s.c

    def wall[w: Int](self, c: SIMD[Self.dt, w]) -> SIMD[Self.dt, w]:
        """Field value just outside the last row, for `Rows.wall`."""
        return c

    def step[w: Int](
        self, c: SIMD[Self.dt, w], s: Stencil[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        """New field value. `c` is the old value.

        `s` holds mu for Model B and the field for Model A.
        """
        ...

    def noise(self, p: Site, seed: UInt64, step: UInt64) -> Scalar[Self.dt]:
        """Noise before it is multiplied by its strength."""
        ...

    def _to_device_type[E: DeviceTypeEncoder](
        self, mut encoder: E, target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


struct TDGL[dtype: DType](Model):
    """`dψ/dt = ψ - ψ³ + h + ∇²ψ + noise`."""

    comptime dt = Self.dtype
    comptime device_type = Self
    comptime conserved = False
    comptime rows = Rows.periodic

    var step_dt: Scalar[Self.dtype]
    var inv_dx2: Scalar[Self.dtype]
    var h: Scalar[Self.dtype]

    def __init__(out self, step_dt: Float64, dx: Float64, h: Float64):
        self.step_dt = Scalar[Self.dtype](step_dt)
        self.inv_dx2 = Scalar[Self.dtype](1.0 / (dx * dx))
        self.h = Scalar[Self.dtype](h)

    def step[w: Int](
        self, c: SIMD[Self.dt, w], s: Stencil[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        var lap = (s.ip + s.im + s.jp + s.jm - 4.0 * c) * self.inv_dx2
        return c + self.step_dt * (c - c * c * c + self.h + lap)

    def noise(self, p: Site, seed: UInt64, step: UInt64) -> Scalar[Self.dt]:
        return gaussian[Self.dt](seed, step, UInt64(p.i * p.nx + p.j))


struct CHC[dtype: DType](Model):
    """`dψ/dt = ∇²μ + noise`, with `μ = -ψ + ψ³ - ∇²ψ`."""

    comptime dt = Self.dtype
    comptime device_type = Self
    comptime conserved = True
    comptime rows = Rows.periodic

    var step_dt: Scalar[Self.dtype]
    var inv_dx2: Scalar[Self.dtype]

    def __init__(out self, step_dt: Float64, dx: Float64):
        self.step_dt = Scalar[Self.dtype](step_dt)
        self.inv_dx2 = Scalar[Self.dtype](1.0 / (dx * dx))

    def mu[w: Int](
        self, s: Stencil[Self.dt, w], v: SIMD[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        var c = s.c
        var lap = (s.ip + s.im + s.jp + s.jm - 4.0 * c) * self.inv_dx2
        return -c + c * c * c - lap

    def step[w: Int](
        self, c: SIMD[Self.dt, w], s: Stencil[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        var div = s.ip + s.im + s.jp + s.jm - 4.0 * s.c
        return c + self.step_dt * div * self.inv_dx2

    def noise(self, p: Site, seed: UInt64, step: UInt64) -> Scalar[Self.dt]:
        # Divergence of a random flux. Cell k has two random numbers:
        # 2k is its flux to column j+1, 2k+1 is its flux to row i+1.
        var here = UInt64(2 * (p.i * p.nx + p.j))
        return (
            gaussian[Self.dt](seed, step, here)
            - gaussian[Self.dt](seed, step, UInt64(2 * (p.i * p.nx + p.jm)))
            + gaussian[Self.dt](seed, step, here + 1)
            - gaussian[Self.dt](
                seed, step, UInt64(2 * (p.im * p.nx + p.j) + 1)
            )
        )


struct SDSD[dtype: DType](Model):
    """`dψ/dt = ∇²μ + noise`, with `μ = -ψ + ψ³ - ½∇²ψ + V(z)`.

    The surface is at the last row.
    """

    comptime dt = Self.dtype
    comptime device_type = Self
    comptime conserved = True
    comptime rows = Rows.wall

    var step_dt: Scalar[Self.dtype]
    var inv_dx2: Scalar[Self.dtype]
    var h1: Scalar[Self.dtype]
    var y1: Scalar[Self.dtype]
    var y2: Scalar[Self.dtype]

    def __init__(
        out self,
        step_dt: Float64,
        dx: Float64,
        h1: Float64,
        g: Float64,
        gamma: Float64,
    ):
        self.step_dt = Scalar[Self.dtype](step_dt)
        self.inv_dx2 = Scalar[Self.dtype](1.0 / (dx * dx))
        self.h1 = Scalar[Self.dtype](h1)
        self.y1 = Scalar[Self.dtype](gamma / dx)
        self.y2 = Scalar[Self.dtype](gamma / dx - g)

    def mu[w: Int](
        self, s: Stencil[Self.dt, w], v: SIMD[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        var c = s.c
        # Keep this order of operations: regrouping changes the last digit
        # of the results.
        var sum = s.im + s.ip + s.jm + s.jp - 4.0 * c
        return -c + c * c * c - 0.5 * sum * self.inv_dx2 + v

    def wall[w: Int](self, c: SIMD[Self.dt, w]) -> SIMD[Self.dt, w]:
        # Solves gamma * (wall - c) / dx = h1 + g * wall for wall.
        return (self.h1 + self.y1 * c) / self.y2

    def step[w: Int](
        self, c: SIMD[Self.dt, w], s: Stencil[Self.dt, w]
    ) -> SIMD[Self.dt, w]:
        # At the first and last rows the missing neighbour equals the cell,
        # so the flux there is zero.
        var div = s.jp + s.jm - 2.0 * s.c
        div += s.im - s.c
        div += s.ip - s.c
        return c + self.step_dt * div * self.inv_dx2

    def noise(self, p: Site, seed: UInt64, step: UInt64) -> Scalar[Self.dt]:
        # No flux through the first and last rows.
        var here = UInt64(2 * (p.i * p.nx + p.j))
        var v = gaussian[Self.dt](seed, step, here) - gaussian[Self.dt](
            seed, step, UInt64(2 * (p.i * p.nx + p.jm))
        )
        if not p.last:
            v += gaussian[Self.dt](seed, step, here + 1)
        if p.i > 0:
            v -= gaussian[Self.dt](
                seed, step, UInt64(2 * (p.im * p.nx + p.j) + 1)
            )
        return v
