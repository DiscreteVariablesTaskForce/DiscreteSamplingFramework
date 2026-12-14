from .executor import Executor  # noqa

try:
    from .executor_MPI import Executor_MPI  # noqa
except (ImportError, RuntimeError) as _mpi_import_error:
    # MPI is not available, so only the serial Executor works
    _MPI_IMPORT_ERROR = _mpi_import_error

    class Executor_MPI:  # noqa: N801
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Executor_MPI needs mpi4py and smccomponents, which could not be "
                f"imported: {_MPI_IMPORT_ERROR}") from _MPI_IMPORT_ERROR
