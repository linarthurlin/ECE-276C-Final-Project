"""Kill only a launched server and its children if the Python owner exits."""

import ctypes
import os
import subprocess
from ctypes import wintypes


def _create_job(kernel):
    from ctypes import c_longlong, c_size_t

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", c_longlong),
            ("job_time", c_longlong),
            ("flags", wintypes.DWORD),
            ("min_working_set", c_size_t),
            ("max_working_set", c_size_t),
            ("active_processes", wintypes.DWORD),
            ("affinity", c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits),
            ("io_counters", ctypes.c_ulonglong * 6),
            ("memory_limits_and_peaks", c_size_t * 4),
        ]

    handle = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = handle
    kernel.SetInformationJobObject.argtypes = [
        handle,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel.CloseHandle.argtypes = [handle]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(
            job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    except BaseException:
        kernel.CloseHandle(job)
        raise
    return job


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("reserved", wintypes.LPWSTR),
        ("desktop", wintypes.LPWSTR),
        ("title", wintypes.LPWSTR),
        ("window_parameters", wintypes.DWORD * 7),
        ("flags", wintypes.DWORD),
        ("show", wintypes.WORD),
        ("reserved_bytes", wintypes.WORD),
        ("reserved_ptr", ctypes.c_void_p),
        ("stdin", wintypes.HANDLE),
        ("stdout", wintypes.HANDLE),
        ("stderr", wintypes.HANDLE),
        ("attributes", ctypes.c_void_p),
    ]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [
        ("process", wintypes.HANDLE),
        ("thread", wintypes.HANDLE),
        ("pid", wintypes.DWORD),
        ("tid", wintypes.DWORD),
    ]


def _create_process(
    kernel, job, command, cwd, input_handle, output_handle, environment=None
):
    """Use STARTUPINFOEX Job and handle lists in the same CreateProcessW call."""
    ptr = ctypes.c_void_p
    size = ctypes.c_size_t
    kernel.InitializeProcThreadAttributeList.argtypes = [
        ptr,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(size),
    ]
    kernel.UpdateProcThreadAttribute.argtypes = [
        ptr,
        wintypes.DWORD,
        size,
        ptr,
        size,
        ptr,
        ptr,
    ]
    kernel.DeleteProcThreadAttributeList.argtypes = [ptr]
    kernel.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ptr,
        ptr,
        wintypes.BOOL,
        wintypes.DWORD,
        ptr,
        wintypes.LPCWSTR,
        ptr,
        ctypes.POINTER(_ProcessInfo),
    ]
    length = size()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(length))
    attributes = ctypes.create_string_buffer(length.value)
    if not kernel.InitializeProcThreadAttributeList(
        attributes, 2, 0, ctypes.byref(length)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        jobs = (wintypes.HANDLE * 1)(job)
        handles = (wintypes.HANDLE * 2)(input_handle, output_handle)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST, PROC_THREAD_ATTRIBUTE_HANDLE_LIST
        for attribute, values in ((0x2000D, jobs), (0x20002, handles)):
            if not kernel.UpdateProcThreadAttribute(
                attributes, 0, attribute, values, ctypes.sizeof(values), None, None
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupInfoEx(
            cb=ctypes.sizeof(_StartupInfoEx),
            attributes=ctypes.addressof(attributes),
            flags=0x100,
            stdin=input_handle,
            stdout=output_handle,
            stderr=output_handle,
        )
        result = _ProcessInfo()
        cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
        flags = 0x80000 | subprocess.CREATE_NO_WINDOW  # EXTENDED_STARTUPINFO_PRESENT
        environment_block = None
        if environment is not None:
            entries = sorted(environment.items(), key=lambda item: item[0].casefold())
            block = "\0".join("{}={}".format(key, value) for key, value in entries)
            environment_block = ctypes.create_unicode_buffer(block + "\0\0")
            environment_pointer = ctypes.cast(environment_block, ptr)
            flags |= 0x400  # CREATE_UNICODE_ENVIRONMENT
        else:
            environment_pointer = None
        if not kernel.CreateProcessW(
            command[0],
            cmdline,
            None,
            None,
            True,
            flags,
            environment_pointer,
            str(cwd),
            ctypes.byref(startup),
            ctypes.byref(result),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(result.thread)
        return result
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)


class _OwnedProcess:
    def __init__(self, result):
        self.pid = result.pid
        self._handle = subprocess.Handle(result.process)
        self.returncode = None

    def wait(self, timeout):
        import _winapi

        if (
            _winapi.WaitForSingleObject(self._handle, round(timeout * 1000))
            == _winapi.WAIT_TIMEOUT
        ):
            raise subprocess.TimeoutExpired(str(self.pid), timeout)
        self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def poll(self):
        try:
            return self.wait(0)
        except subprocess.TimeoutExpired:
            return None

    def terminate(self):
        import _winapi

        if self.poll() is None:
            try:
                _winapi.TerminateProcess(self._handle, 1)
            except PermissionError:
                if self.poll() is None:
                    raise

    kill = terminate


def spawn_owned(command, cwd, log=None, environment=None):
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    job = _create_job(kernel)
    try:
        with open(os.devnull, "r+b") as null:
            # Duplicate only these handles into the child; keep the job handle private.
            stdin = os.dup(null.fileno())
            try:
                stdout = os.dup((log or null).fileno())
                try:
                    for fd in (stdin, stdout):
                        os.set_inheritable(fd, True)
                    info = _create_process(
                        kernel,
                        job,
                        command,
                        cwd,
                        msvcrt.get_osfhandle(stdin),
                        msvcrt.get_osfhandle(stdout),
                        environment,
                    )
                finally:
                    os.close(stdout)
            finally:
                os.close(stdin)
        return _OwnedProcess(info), lambda: kernel.CloseHandle(job)
    except BaseException:
        kernel.CloseHandle(job)
        raise
