"""Fit simulated textile shells and raised hems onto the Wolf 2W skeleton."""

import numpy as np
import wolf_pack


def unit(a):
    return a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def build(body, cache):
    def drape(name, p):
        offset = cache[name]
        assert p.shape == offset.shape
        return p + offset

    pack, faces, harness_start = wolf_pack.build(drape)
    pack[:, 14] = 36 + (pack[:, 14] - 36) * 0.5
    pack[harness_start:, 14] += 8
    parts = [pack]
    indices = [faces.astype(int)]
    xyz = body[:, 1:4] * 1000
    for arm in (True, False):
        for sign in (-1, 1):
            name = ("sleeve" if arm else "leg") + str(sign)
            rest = cache[name + "_rest"].astype(float)
            delta = cache[name].astype(float)
            h, w = rest.shape[:2]
            axis = 0 if arm else 1
            center = rest.mean(1, keepdims=True)
            radial = unit(rest - center)
            # Retain the compressed cloth ridges, limiting inward travel at the lining.
            displacement = (delta * radial).sum(2, keepdims=True)
            shell = (
                rest
                + delta
                + radial * (np.maximum(-6, displacement * 1.42) - displacement)
            )
            for _ in range(2):
                shell[1:-1] = 0.48 * shell[1:-1] + 0.13 * (
                    shell[2:]
                    + shell[:-2]
                    + np.roll(shell[1:-1], 1, 1)
                    + np.roll(shell[1:-1], -1, 1)
                )
            fit = np.minimum(
                smooth(0, 9, np.arange(h)), smooth(0, 9, np.arange(h)[::-1])
            )
            shell = center + (shell - center) * (0.795 + 0.205 * fit[:, None, None])
            coord = rest[:, 0, axis] * (sign if arm else 1)
            along = abs(xyz[:, 0]) if arm else xyz[:, 1]
            region = (xyz[:, 0] * sign > 0) & (along >= coord[0]) & (along <= coord[-1])
            if arm:
                region &= xyz[:, 1] > 1270
            # Pull covered original fabric inside. Keep the shoulders, hands and boots intact.
            row = np.interp(along[region], coord, np.arange(h))
            centre = np.column_stack(
                [np.interp(row, np.arange(h), center[:, 0, j]) for j in range(3)]
            )
            inset = xyz[region] - centre
            inset[:, axis] = 0
            t = smooth(0, 3, row) * smooth(0, 3, h - 1 - row)
            xyz[region] -= inset * (
                0.32
                * t[:, None]
                * smooth(1, 7, row)[:, None]
                * smooth(1, 7, h - 1 - row)[:, None]
            )
            # Tuck both open edges under the adjacent padding.
            for k, scale in [(0, 0.65), (1, 0.91), (-1, 0.66), (-2, 0.92)]:
                shell[k] = center[k] + (shell[k] - center[k]) * scale
            pair = (
                ([19, 20] if sign == 1 else [32, 33])
                if arm
                else ([1, 2] if sign == 1 else [5, 6])
            )

            def sew(
                surface,
                uv,
                rows,
                reverse=False,
                pair=pair,
                arm=arm,
                sign=sign,
                coord=coord,
            ):
                height, width = surface.shape[:2]
                ids = np.arange(height * width).reshape(height, width)
                a, b, c, d = [
                    e.ravel()
                    for e in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1])
                ]
                tri = np.vstack((np.stack([a, b, c], 1), np.stack([a, c, d], 1)))
                if (sign < 0 if arm else sign > 0) ^ reverse:
                    tri = tri[:, ::-1]
                p = surface.reshape(-1, 3) * 0.001
                u, v, w0 = p[tri].transpose(1, 0, 2)
                normals = np.zeros_like(p)
                for j in range(3):
                    np.add.at(normals, tri[:, j], np.cross(v - u, w0 - u))
                n = unit(normals)
                tangent = unit(np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)]))
                # Equal weights on seam duplicates and all trim at the same station.
                dist = coord[rows].flatten()
                weight = smooth(437, 526, dist) if arm else 1 - smooth(500, 655, dist)
                verts = np.c_[
                    np.zeros(len(p)),
                    p,
                    n,
                    tangent,
                    np.cross(n, tangent),
                    weight,
                    uv.reshape(-1, 2),
                ].astype("<f4")
                verts.view("u2")[:, :2] = pair
                indices.append(tri + sum(map(len, parts)))
                parts.append(verts)

            # Split the UV seam on the inside of the sleeve/trouser leg.
            start = w // 2 if arm else w // 4

            def panel(
                rr,
                cc,
                lift,
                band=False,
                shell=shell,
                radial=radial,
                w=w,
                h=h,
                start=start,
                sew=sew,
                sign=sign,
            ):
                x, y = np.meshgrid(cc, rr)
                j = (x + start) % w
                pos = (
                    shell[y, j]
                    + radial[y, j] * np.broadcast_to(lift, x.shape)[..., None]
                )
                u = 0.515 + 0.466 * (x / w)
                v = 0.025 + 0.94 * (y / (h - 1))
                if band:
                    u = 0.014 + 0.22 * (x / w)
                    v = 0.03 + 0.42 * v
                sew(pos, np.stack([u + 32, v], 2), y)

            panel(np.arange(h), np.arange(w + 1), 0)
            # Double turned seams and separate dark cuff bands.
            for row in (h - 7,) if arm else (3,):
                panel(
                    np.arange(row, row + 4),
                    np.arange(w + 1),
                    np.array([-0.6, 3.4, 3.4, -0.6])[:, None],
                    True,
                )
            for col in [w // 2, w // 2 + w // 4]:
                panel(
                    np.arange(3, h - 3), np.arange(col - 1, col + 2), [-0.4, 2.6, -0.4]
                )
            # Reinforcing piece wraps over the elbow / knee with a raised rolled border.
            mid = w * 3 // 4 if arm else w // 2
            low, high = (17, 32) if arm else (28, 49)
            y, x = np.mgrid[low:high, mid - 8 : mid + 9]
            edge = np.minimum(np.minimum(y - low, high - 1 - y), 8 - abs(x - mid))
            lift = np.where(
                edge == 0, -1, np.where(edge == 1, 5.2, 2.5 + 1.8 * np.cos(y * 2.15))
            )
            panel(np.arange(low, high), np.arange(mid - 8, mid + 9), lift, True)
            if arm:
                # Padded yoke with five quilted channels, turned under on all sides.
                row, col = np.mgrid[0:36, 0:41]
                t = row / 35
                u = col / 40
                phi = (u - 0.5) * 3.85
                d = 185 + 160 * t + 15 * np.sin(phi) ** 2 * (1 - 2 * t)
                edge = np.minimum.reduce((row, 35 - row, col, 40 - col))
                puff = 6 * np.sin(5 * np.pi * t) ** 2
                rim = np.where(edge == 0, -16, np.where(edge == 1, 2.8, 0))
                r = 91 + puff + rim - 9 * t + 5 * np.sin(t * np.pi)
                y = 1524 - 36 * t * t + r * np.cos(phi)
                z = 12 + (r + 10) * np.sin(phi)
                pad = np.stack((d * sign, y, z), 2)
                uv = np.stack((44.525 + u * 0.43, 0.12 + 0.42 * t), 2)
                first = len(parts)
                sew(pad, uv, np.zeros_like(row))
                # Blend from clavicle to upper arm. Pad weights must follow the
                # shoulder rather than the independent bend at the elbow.
                parts[first].view("u2")[:, :2] = [pair[0] - 1, pair[0]]
                parts[first][:, 13] = smooth(177, 275, d).flatten()
                for line in (1, 34):
                    rr = np.array([line - 0.45, line, line + 0.45])
                    section = pad[line][None, :, :].repeat(3, axis=0)
                    section[:, :, 0] += (rr - line)[:, None] * sign * 4
                    section[1, :, 1] += 1.8 * np.cos(phi[line])
                    section[1, :, 2] += 1.8 * np.sin(phi[line])
                    coords = np.stack(
                        (
                            44.025 + u[:3] * 0.18,
                            0.67 + np.arange(3)[:, None] * 0.02 + u[:3] * 0.01,
                        ),
                        2,
                    )
                    sew(section, coords, np.zeros_like(row[:3]))
                    parts[-1].view("u2")[:, :2] = [pair[0] - 1, pair[0]]
                    parts[-1][:, 13] = np.tile(smooth(177, 275, d[line]), 3)
    # Remove the original shoulder bulge under the padded yoke.
    dx = np.abs(xyz[:, 0])
    cover = smooth(179, 236, dx) * smooth(355, 310, dx) * smooth(1440, 1520, xyz[:, 1])
    xyz[:, 1] -= 14 * cover
    xyz[:, 2] -= (xyz[:, 2] - 12) * 0.19 * cover
    body[:, 1:4] = xyz * 0.001
    v = np.vstack(parts)
    f = np.vstack(indices)
    assert len(v) < 65536 and np.isfinite(v).all() and f.max() < len(v)
    return (pack, faces), (v[len(pack) :], f[len(faces) :] - len(pack))
