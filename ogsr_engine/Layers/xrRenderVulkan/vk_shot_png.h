// Windows user screenshots. Explicit file names and save previews keep their legacy path.
#pragma once
#if defined(_WIN32)
#include <future>
#include <wincodec.h>
#include <wrl/client.h>
#pragma comment(lib,"windowscodecs.lib")
#pragma comment(lib,"ole32.lib")

namespace UserShot {
inline std::wstring nativePath(const char* path)
{
    wchar_t wide[4096];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, 4096) &&
        !MultiByteToWideChar(CP_ACP, 0, path, -1, wide, 4096)) return {};
    return wide;
}

inline HRESULT encode(IStream* file, const u8* bgra, UINT w, UINT h)
{
    using Microsoft::WRL::ComPtr;
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapEncoder> encoder;
    ComPtr<IWICBitmapFrameEncode> frame;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(factory.GetAddressOf()));
    if (SUCCEEDED(hr)) hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder);
    if (SUCCEEDED(hr)) hr = encoder->Initialize(file, WICBitmapEncoderNoCache);
    if (SUCCEEDED(hr)) hr = encoder->CreateNewFrame(&frame, nullptr);
    if (SUCCEEDED(hr)) hr = frame->Initialize(nullptr);
    if (SUCCEEDED(hr)) hr = frame->SetSize(w,h);
    auto fmt = GUID_WICPixelFormat24bppBGR;
    if (SUCCEEDED(hr)) hr = frame->SetPixelFormat(&fmt);
    if (FAILED(hr) || fmt != GUID_WICPixelFormat24bppBGR) return E_FAIL;
    std::vector<u8> row(w*3);
    for (UINT y=0; y<h; ++y) {
        const u8* src = bgra + size_t(y)*w*4;
        for (UINT x=0; x<w; ++x) memcpy(row.data()+x*3,src+x*4,3);
        hr = frame->WritePixels(1,w*3,w*3,row.data());
        if (FAILED(hr)) return hr;
    }
    hr = frame->Commit();
    return FAILED(hr) ? hr : encoder->Commit();
}

inline bool save(const char* path, const u8* pixels, UINT w, UINT h)
{
    auto wide = nativePath(path);
    auto slash = wide.find_last_of(L"/\\");
    if (slash == std::wstring::npos || !pixels) return false;
    if (!CreateDirectoryW(wide.substr(0,slash).c_str(),nullptr) && GetLastError()!=ERROR_ALREADY_EXISTS)
        return false;
    HRESULT init = CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    if (FAILED(init) && init != RPC_E_CHANGED_MODE) return false;
    // Encode in memory so no partial file can be mistaken for a finished shot.
    IStream* stream = nullptr;
    bool ok = false;
    if (SUCCEEDED(CreateStreamOnHGlobal(nullptr,TRUE,&stream))) {
        HGLOBAL mem = nullptr;
        STATSTG stat{};
        if (SUCCEEDED(encode(stream,pixels,w,h)) && SUCCEEDED(stream->Stat(&stat,STATFLAG_NONAME)) &&
            stat.cbSize.HighPart==0 && stat.cbSize.LowPart && SUCCEEDED(GetHGlobalFromStream(stream,&mem))) {
            if (void* bytes = GlobalLock(mem)) {
                HANDLE f = CreateFileW(wide.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                if (f != INVALID_HANDLE_VALUE) {
                    DWORD done = 0;
                    ok = WriteFile(f,bytes,stat.cbSize.LowPart,&done,nullptr) && done==stat.cbSize.LowPart;
                    CloseHandle(f);
                    if (!ok) DeleteFileW(wide.c_str());
                }
                GlobalUnlock(mem);
            }
        }
        stream->Release();
    }
    if (SUCCEEDED(init)) CoUninitialize();
    return ok;
}
}
#endif
