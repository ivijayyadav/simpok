from std.python import PythonObject
from std.python import Python
from std.python.bindings import PythonModuleBuilder
from _core_mojo import CHC, Device, Run, SDSD, TDGL, get_device, solve
from std.os import abort


@export
def PyInit_mojo_module() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojo_module")
        m.def_function[_get_device](
            "_get_device", docstring="Probe the default GPU"
        )
        m.def_function[_tdgl_run](
            "_tdgl_run", docstring="Evolve a 2d TDGL field in place"
        )
        m.def_function[_chc_run](
            "_chc_run", docstring="Evolve a 2d CHC field in place"
        )
        m.def_function[_sdsd_run](
            "_sdsd_run", docstring="Evolve a 2d SDSD field in place"
        )
        return m.finalize()
    except e:
        abort(String("error creating Python Mojo module: ", e))


def _get_device() raises -> PythonObject:
    var available, name, reason = get_device()
    return Python.tuple(
        PythonObject(available), PythonObject(name), PythonObject(reason)
    )


def _run(params: PythonObject) raises -> Run:
    """Reads the values common to all solvers: the first six and last six.

    The values in between belong to the model.
    """
    var n = len(params)
    return Run(
        ny=Int(py=params[0]),
        nx=Int(py=params[1]),
        nsteps=Int(py=params[2]),
        nevery=Int(py=params[3]),
        step_dt=Float64(py=params[4]),
        dx=Float64(py=params[5]),
        eps=Float64(py=params[n - 6]),
        seed=UInt64(Int(py=params[n - 5])),
        step0=Int(py=params[n - 4]),
        single=Bool(py=params[n - 3]),
        threads=Int(py=params[n - 2]),
        device=Device(Int(py=params[n - 1])),
    )


def _tdgl_run(
    field: PythonObject, snaps: PythonObject, params: PythonObject
) raises -> PythonObject:
    var run = _run(params)
    var h = Float64(py=params[6])

    def go[dt: DType]() raises {imm} -> String:
        return solve(
            TDGL[dt](run.step_dt, run.dx, h),
            run,
            Int(py=field.ctypes.data),
            Int(py=snaps.ctypes.data),
        )

    return PythonObject(
        go[DType.float32]() if run.single else go[DType.float64]()
    )


def _chc_run(
    field: PythonObject, snaps: PythonObject, params: PythonObject
) raises -> PythonObject:
    var run = _run(params)

    def go[dt: DType]() raises {imm} -> String:
        return solve(
            CHC[dt](run.step_dt, run.dx),
            run,
            Int(py=field.ctypes.data),
            Int(py=snaps.ctypes.data),
        )

    return PythonObject(
        go[DType.float32]() if run.single else go[DType.float64]()
    )


def _sdsd_run(
    field: PythonObject,
    pot: PythonObject,
    snaps: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    var run = _run(params)
    var h1 = Float64(py=params[6])
    var g = Float64(py=params[7])
    var gamma = Float64(py=params[8])

    def go[dt: DType]() raises {imm} -> String:
        return solve(
            SDSD[dt](run.step_dt, run.dx, h1, g, gamma),
            run,
            Int(py=field.ctypes.data),
            Int(py=snaps.ctypes.data),
            Int(py=pot.ctypes.data),
        )

    return PythonObject(
        go[DType.float32]() if run.single else go[DType.float64]()
    )
