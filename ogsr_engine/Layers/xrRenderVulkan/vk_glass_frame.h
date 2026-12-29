// Windows painted as one opaque picture: glas\glas_windows1, _windows2b, _windows3b, _windows6
// and glas_ch_01 have a frame and panes in the colour and nothing in the alpha. Other window
// textures of the same set carry the frame in the alpha (glas_windows6b is the very picture of
// glas_windows6, glas_windows4a that of _windows4). This header makes the missing alpha, once,
// while the texture loads: 1 = painted frame, 0 = pane.
//
// What a frame looks like in a picture: straight bars along the axes. Their edges run straight
// for a long way, two edges stand close together, and all bars hang together with the border.
// The numbers were fitted against the two alphas above: 92% and 100% of the artist's frame is
// found; what is found beyond it is mostly the putty along the panes.
//
// Included by vk_world_material.cpp; the particle pass reads its sprites with Decode (ReadSprite).
#pragma once
#include "vk_texture.h"

namespace VK {
namespace GlassFrame {

struct Picture { u32 w = 0, h = 0; xr_vector<Fvector> c; xr_vector<u8> a; xr_vector<float> fine; };   // colour 0..1, alpha, alpha 0..255 not cut to whole steps

// One mip of BC1 (block 8) or BC2/BC3 (block 16, colour in the second half). colour = false: the alpha alone.
inline void Decode(const u8* src, u32 block, bool bc3, u32 w, u32 h, Picture& out, bool colour = true)
{
    out.w = w; out.h = h;
    out.c.assign(colour ? size_t(w) * h : 0, Fvector{0.f, 0.f, 0.f});
    out.a.assign(size_t(w) * h, 255);
    out.fine.assign(out.c.size(), 255.f);
    for (u32 by = 0; by < (h + 3) / 4; ++by)
        for (u32 bx = 0; bx < (w + 3) / 4; ++bx, src += block)
        {
            const u8* col = src + (block - 8);
            const u16 c0 = u16(col[0] | (col[1] << 8)), c1 = u16(col[2] | (col[3] << 8));
            Fvector p[4];
            p[0].set(float(c0 >> 11) / 31.f, float((c0 >> 5) & 63) / 63.f, float(c0 & 31) / 31.f);
            p[1].set(float(c1 >> 11) / 31.f, float((c1 >> 5) & 63) / 63.f, float(c1 & 31) / 31.f);
            const bool four = block == 16 || c0 > c1;
            if (four) { p[2].lerp(p[0], p[1], 1.f / 3.f); p[3].lerp(p[0], p[1], 2.f / 3.f); }
            else      { p[2].lerp(p[0], p[1], .5f);       p[3].set(0.f, 0.f, 0.f); }
            u32 bits; memcpy(&bits, col + 4, 4);
            u64 abits = 0; memcpy(&abits, src, 8);
            for (u32 i = 0; i < 16; ++i)
            {
                const u32 x = bx * 4 + (i & 3), y = by * 4 + (i >> 2);
                if (x >= w || y >= h) continue;
                const u32 k = (bits >> (2 * i)) & 3;
                if (colour) out.c[size_t(y) * w + x] = p[k];
                float a = 255.f;
                if (block == 8) a = (!four && k == 3) ? 0.f : 255.f;
                else if (!bc3)  a = float(((abits >> (4 * i)) & 15) * 17);
                else
                {
                    const float a0 = src[0], a1 = src[1]; const int n = int((abits >> (16 + 3 * i)) & 7);
                    a = n == 0 ? a0 : n == 1 ? a1 : a0 > a1 ? ((8 - n) * a0 + (n - 1) * a1) / 7.f
                         : n == 6 ? 0.f : n == 7 ? 255.f : ((6 - n) * a0 + (n - 1) * a1) / 5.f;
                }
                out.a[size_t(y) * w + x] = u8(a);
                if (colour) out.fine[size_t(y) * w + x] = a;
            }
        }
}

// The bars of one direction, added to `mask`. across = 0: lines along x, 1: lines along y.
inline void Bars(const Picture& pic, const Fvector& mean, u32 across, xr_vector<u8>& mask)
{
    const float kEdge = .05f;                            // colour step that makes an edge
    const float side  = float(std::min(pic.w, pic.h));
    const int   n     = int(across ? pic.w : pic.h);     // across the bar
    const int   len   = int(across ? pic.h : pic.w);     // along the bar
    const int   gap   = int(.11f * side + .5f);          // two edges of one bar
    const int   bar   = int(.35f * side + .5f);          // no bar is shorter than a pane
    const float wide  = .22f * side;                     // and none is wider than this
    const int   half  = int(.4f * side) / 2;             // an edge is averaged over 0.4 of the side

    auto at   = [&](int i, int j) -> const Fvector& { return across ? pic.c[size_t(j) * pic.w + i] : pic.c[size_t(i) * pic.w + j]; };
    auto rms  = [](const Fvector& a, const Fvector& b) { return a.distance_to(b) * .57735f; };
    auto near_ = [](int v, int hi) { return std::clamp(v, 0, hi - 1); };

    xr_vector<Fvector> s(size_t(n) * len);               // colour averaged along the line
    for (int i = 0; i < n; ++i)
    {
        Fvector sum{0.f, 0.f, 0.f};
        for (int k = -half; k <= half; ++k) sum.add(at(i, near_(k, len)));
        for (int j = 0; j < len; ++j)
        {
            s[size_t(i) * len + j].mul(sum, 1.f / float(2 * half + 1));
            sum.add(at(i, near_(j + half + 1, len))).sub(at(i, near_(j - half, len)));
        }
    }
    xr_vector<float> edge(size_t(n) * len, 0.f);         // 0 = not a straight edge
    for (int i = 0; i < n; ++i)
    {
        const int lo = near_(i - 1, n), hi = near_(i + 1, n);
        auto step = [&](int j) { j = near_(j, len); return rms(at(hi, j), at(lo, j)); };
        float sum = 0.f;
        for (int k = -half; k <= half; ++k) sum += step(k);
        for (int j = 0; j < len; ++j)
        {
            const float e = rms(s[size_t(hi) * len + j], s[size_t(lo) * len + j]);
            // straight = the single steps add up instead of cancelling out
            if (e > kEdge && e > .6f * sum / float(2 * half + 1)) edge[size_t(i) * len + j] = e;
            sum += step(j + half + 1) - step(j - half);
        }
    }
    xr_vector<u8> fill(size_t(n) * len, 0), line(n), strong(n);
    auto close = [&](int j, float over, xr_vector<u8>& r) {      // fill between edges; the border is one
        std::fill(r.begin(), r.end(), u8(0));
        for (int p = 0, q = 1; q < n; ++q)
        {
            if (q != n - 1 && edge[size_t(q) * len + j] <= over) continue;
            if (q - p <= gap) for (int i = p; i <= q; ++i) r[i] = 1;
            p = q;
        }
    };
    for (int j = 0; j < len; ++j)
    {
        close(j, 0.f, line);
        close(j, 2.f * kEdge, strong);
        for (int q = 0; q < n;)
        {
            if (!line[q]) { ++q; continue; }
            const int p = q;
            Fvector sum{0.f, 0.f, 0.f};
            for (; q < n && line[q]; ++q) sum.add(s[size_t(q) * len + j]);
            // Wider than a bar and coloured like the rest: a pattern (corrugated plastic), not a bar.
            if (float(q - p) > wide && rms(sum.mul(1.f / float(q - p)), mean) < .05f)
                for (int i = p; i < q; ++i) line[i] = strong[i];
        }
        for (int i = 0; i < n; ++i) fill[size_t(i) * len + j] = line[i];
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < len;)
        {
            if (!fill[size_t(i) * len + j]) { ++j; continue; }
            const int p = j;
            while (j < len && fill[size_t(i) * len + j]) ++j;
            if (j - p >= bar)
                for (int k = p; k < j; ++k) mask[across ? size_t(k) * pic.w + i : size_t(i) * pic.w + k] = 1;
        }
}

// Everything that hangs together with the border. Loose stripes on a pane are streaks.
inline void KeepFromBorder(u32 w, u32 h, xr_vector<u8>& mask)
{
    xr_vector<u32> todo;
    auto take = [&](u32 x, u32 y) { u8& m = mask[size_t(y) * w + x]; if (m == 1) { m = 2; todo.push_back(y * w + x); } };
    for (u32 x = 0; x < w; ++x) { take(x, 0); take(x, h - 1); }
    for (u32 y = 0; y < h; ++y) { take(0, y); take(w - 1, y); }
    while (!todo.empty())
    {
        const u32 k = todo.back(), x = k % w, y = k / w; todo.pop_back();
        if (x) take(x - 1, y);
        if (y) take(x, y - 1);
        if (x + 1 < w) take(x + 1, y);
        if (y + 1 < h) take(x, y + 1);
    }
    for (u8& m : mask) m = m == 2;
}

// Two bars of one frame often run side by side with a dark groove between them. No pane is
// that narrow: a gap up to `gap` texels inside a row or a column belongs to the frame.
inline void CloseGrooves(u32 w, u32 h, u32 gap, xr_vector<u8>& mask)
{
    const xr_vector<u8> was = mask;
    auto line = [&](size_t start, size_t step, u32 count)
    {
        u32 last = 0;       // one past the previous frame texel; the picture's edge counts as one
        for (u32 i = 0; i <= count; ++i)
        {
            if (i < count && !was[start + i * step]) continue;
            if (i - last <= gap)
                for (u32 k = last; k < i; ++k) mask[start + k * step] = 1;
            last = i + 1;
        }
    };
    for (u32 y = 0; y < h; ++y) line(size_t(y) * w, 1, w);
    for (u32 x = 0; x < w; ++x) line(x, w, h);
}

// The picture `file` with its frame in the alpha, or null: it has an alpha of its own, or a
// format this does not read. The caller owns the texture. `like` = the same file as loaded.
inline CVulkanTexture* Build(const char* file, const CVulkanTexture& like)
{
    IReader* F = FS.r_open(file);
    if (!F) return nullptr;
    const u8*    d    = static_cast<const u8*>(F->pointer());
    const size_t size = size_t(F->length());
    CVulkanTexture* out = nullptr;
    do {
        if (size < 128 || memcmp(d, "DDS ", 4)) break;
        auto dw = [&](u32 o) { u32 v; memcpy(&v, d + o, 4); return v; };
        const u32  h = dw(12), w = dw(16), mips = std::max(1u, dw(28));
        const bool bc1 = !memcmp(d + 84, "DXT1", 4), bc2 = !memcmp(d + 84, "DXT3", 4), bc3 = !memcmp(d + 84, "DXT5", 4);
        if (!(bc1 || bc2 || bc3) || w < 32 || h < 32 || w > 2048 || h > 2048 || mips > 12) break;
        const u32 block = bc1 ? 8 : 16;

        CTimer t; t.Start();
        Picture pic;
        xr_vector<u8>    data, mask;
        xr_vector<float> share;      // of the frame, this mip
        size_t at = 128;
        u32 made = 0;
        float found = 0.f;
        for (u32 mw = w, mh = h; made < mips; ++made)
        {
            const size_t bytes = size_t((mw + 3) / 4) * ((mh + 3) / 4) * block;
            if (at + bytes > size) break;
            Decode(d + at, block, bc3, mw, mh, pic);
            at += bytes;
            const size_t n = size_t(mw) * mh;
            if (!made)
            {
                u64 alpha = 0;
                for (u8 a : pic.a) alpha += a;
                if (float(alpha) / (255.f * float(n)) < .985f) { made = 0; break; }   // glassMask() in glass.glsl
                Fvector mean{0.f, 0.f, 0.f};
                for (const Fvector& c : pic.c) mean.add(c);
                mean.mul(1.f / float(n));
                mask.assign(n, 0);
                Bars(pic, mean, 0, mask);
                Bars(pic, mean, 1, mask);
                KeepFromBorder(w, h, mask);
                CloseGrooves(w, h, std::max(2u, std::min(w, h) * 6 / 100), mask);
                share.resize(n);
                for (size_t i = 0; i < n; ++i) { share[i] = mask[i]; found += mask[i]; }
                found /= float(n);
            }
            else
            {
                const u32 pw = std::max(1u, w >> (made - 1)), ph = std::max(1u, h >> (made - 1));
                xr_vector<float> s(n);
                for (u32 y = 0; y < mh; ++y)
                    for (u32 x = 0; x < mw; ++x)
                    {
                        const u32 x0 = std::min(2 * x, pw - 1), x1 = std::min(2 * x + 1, pw - 1), y0 = std::min(2 * y, ph - 1), y1 = std::min(2 * y + 1, ph - 1);
                        s[size_t(y) * mw + x] = .25f * (share[size_t(y0) * pw + x0] + share[size_t(y0) * pw + x1] + share[size_t(y1) * pw + x0] + share[size_t(y1) * pw + x1]);
                    }
                share.swap(s);
            }
            const size_t o = data.size();
            data.resize(o + n * 4);
            for (size_t i = 0; i < n; ++i)
            {
                u8* p = &data[o + i * 4];
                p[0] = u8(pic.c[i].x * 255.f + .5f); p[1] = u8(pic.c[i].y * 255.f + .5f); p[2] = u8(pic.c[i].z * 255.f + .5f);
                p[3] = u8(share[i] * 255.f + .5f);
            }
            if (mw == 1 && mh == 1) { ++made; break; }
            mw = std::max(1u, mw / 2); mh = std::max(1u, mh / 2);
        }
        if (!made) break;
        const VkFormat f = like.GetFormat();
        const bool srgb = f == VK_FORMAT_BC1_RGB_SRGB_BLOCK || f == VK_FORMAT_BC1_RGBA_SRGB_BLOCK || f == VK_FORMAT_BC2_SRGB_BLOCK || f == VK_FORMAT_BC3_SRGB_BLOCK;
        out = xr_new<CVulkanTexture>();
        out->CreateFromData(data.data(), w, h, srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, data.size(), made);
        if (!out->IsValid()) { xr_delete(out); break; }
        Msg("* [VK Glass] '%s': frame found in %.0f%% of the picture, %.1f ms", file, found * 100.f, t.GetElapsed_sec() * 1000.f);
    } while (false);
    FS.r_close(F);
    return out;
}

}}  // namespace VK::GlassFrame
