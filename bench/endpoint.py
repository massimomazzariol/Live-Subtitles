"""Read the Windows default render endpoint level for loopback diagnostics."""
import ctypes as c
from uuid import UUID


def output_level():
    # Windows SDK mmdeviceapi.h and endpointvolume.h, IUnknown ABI.
    ole = c.OleDLL("ole32")
    ptr = c.c_void_p
    def guid(value):
        return (c.c_byte*16).from_buffer_copy(UUID(value).bytes_le)

    def call(obj, slot, types, *args):
        vtable = c.cast(obj,c.POINTER(c.POINTER(ptr))).contents
        method = c.WINFUNCTYPE(c.HRESULT,ptr,*types)(vtable[slot])
        method(obj,*args)

    enum, device, volume = ptr(),ptr(),ptr()
    ole.CoInitializeEx(None,2)
    try:
        ole.CoCreateInstance(guid("bcde0395-e52f-467c-8e3d-c4579291692e"),None,1,
                             guid("a95664d2-9614-4f35-a746-de8db63617e6"),c.byref(enum))
        call(enum,4,[c.c_int,c.c_int,ptr],0,0,c.byref(device))  # GetDefaultAudioEndpoint
        call(device,3,[ptr,c.c_int,ptr,ptr],guid("5cdf2c82-841e-4546-9722-0cf74078229a"),23,
             None,c.byref(volume))  # Activate IAudioEndpointVolume
        db,level,mute = c.c_float(),c.c_float(),c.c_int()
        call(volume,8,[ptr],c.byref(db))  # GetMasterVolumeLevel
        call(volume,9,[ptr],c.byref(level))  # GetMasterVolumeLevelScalar
        call(volume,15,[ptr],c.byref(mute))  # GetMute
        return dict(muted=bool(mute.value),percent=round(level.value*100,1),db=round(db.value,2))
    finally:
        for obj in (volume,device,enum):
            if obj:
                call(obj,2,[])  # Release
        ole.CoUninitialize()


if __name__ == "__main__":
    print(output_level())
