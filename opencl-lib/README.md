# OpenCL import library (Windows)

Windows ships the Khronos OpenCL loader as `C:\Windows\System32\OpenCL.dll`
but no import library, which Rust OpenCL crates need at link time.

`OpenCL.lib` / `OpenCL.def` here were generated on ykdesk (2026-12-25)
from that DLL's export table (123 functions):

1. `dumpbin /exports C:\Windows\System32\OpenCL.dll` (VS2022 Build Tools)
2. Collect the function names into `OpenCL.def` (`LIBRARY OpenCL` + `EXPORTS`)
3. `lib.exe /def:OpenCL.def /machine:x64 /out:OpenCL.lib`

`trip-gpu/build.rs` adds this directory to the linker search path.
Regenerate the same way if the system OpenCL.dll ever changes.
