"""Read X-Ray chunk streams and D3D9 buffer declarations."""
import struct


def chunks(data):
    offset = 0
    while offset < len(data):
        key, size = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + size > len(data):
            raise ValueError("Truncated chunk")
        yield key, data[offset:offset + size]
        offset += size

def pools(blob, vertices):
    """Read D3D9 declarations from level.geom instead of assuming pool offsets."""
    sizes = (4, 8, 12, 16, 4, 4, 4, 8, 4, 4, 8, 4, 8, 4, 4, 4, 8)
    pos = 4
    result = []
    for _ in range(struct.unpack_from("<I", blob)[0]):
        stride = 0 if vertices else 2
        if vertices:
            while True:
                stream, offset, kind = struct.unpack_from("<HHB", blob, pos)
                pos += 8
                if stream == 255:
                    break
                if stream == 0:
                    stride = max(stride, offset + sizes[kind])
        count = struct.unpack_from("<I", blob, pos)[0]
        pos += 4
        end = pos + count * stride
        if not stride or end > len(blob):
            raise ValueError("Invalid buffer declaration")
        result.append((stride, blob[pos:end]))
        pos = end
    return result
