enum Device:
    case auto
    case gpu
    case cpu

    def __init__(out self, code: Int) raises:
        """The codes match `_DEVICE_CODES` in `_result.py`."""
        if code == 0:
            self = .auto
        elif code == 1:
            self = .gpu
        elif code == 2:
            self = .cpu
        else:
            raise Error("unknown device code ", code)


enum Rows:
    """Boundary at the first and last row. Columns are always periodic."""

    case periodic
    case wall


enum Pass:
    case mu
    case step


@fieldwise_init
struct Run(TrivialRegisterPassable):
    var ny: Int
    var nx: Int
    var nsteps: Int
    var nevery: Int
    var step_dt: Float64
    var dx: Float64
    var eps: Float64
    var seed: UInt64
    var step0: Int
    var single: Bool
    var threads: Int
    var device: Device


@fieldwise_init
struct Stencil[dt: DType, w: Int](TrivialRegisterPassable):
    """Cell value and its four neighbours.

    ip = row i+1, im = row i-1, jp = column j+1, jm = column j-1.
    """

    var c: SIMD[Self.dt, Self.w]
    var ip: SIMD[Self.dt, Self.w]
    var im: SIMD[Self.dt, Self.w]
    var jp: SIMD[Self.dt, Self.w]
    var jm: SIMD[Self.dt, Self.w]


struct Site(TrivialRegisterPassable):
    """Cell position, used to pick its random numbers."""

    var nx: Int
    var i: Int
    var j: Int
    var im: Int
    var jm: Int
    var last: Bool

    def __init__(out self, ny: Int, nx: Int, i: Int, j: Int):
        self.nx = nx
        self.i = i
        self.j = j
        self.im = i - 1 if i > 0 else ny - 1
        self.jm = j - 1 if j > 0 else nx - 1
        self.last = i == ny - 1
