#!/usr/bin/env python3
"""
dxf_to_evac_grid_inline.py

从 DXF 抽取指定图层（闭合多边形）并生成疏散仿真用的 occupancy grid。

此版本将参数（输入路径、图层名、分辨率等）直接写在脚本顶部，便于在不依赖命令行的环境中运行。

输出：
 - occupancy_grid.npy (0 free, 1 obstacle)
 - exits_mask.npy (1 = door/exit)
 - stairs_mask.npy (1 = stair)
 - occupancy_visual.png
 - transform.json
 - 可选 map.pgm / map.yaml（ROS 格式）

用法：直接运行脚本：
    python dxf_to_evac_grid_inline.py

注意：需要安装依赖： ezdxf, shapely, pillow, numpy, matplotlib, opencv-python
    pip install ezdxf shapely pillow numpy matplotlib opencv-python

"""

import os
import json
import numpy as np
from PIL import Image, ImageDraw

# ----------------- 用户可修改的参数（在代码中设置） -----------------
# 输入 DXF 文件路径
INPUT_DXF = '华润2018new2.dxf'
# 输出目录
OUTDIR = 'evac_output_inline'
# 图层名称（根据你提供的 DXF）
LAYER_WALLS = 'wall'
LAYER_DOORS = 'door'
LAYER_STAIRS = 'stair'
LAYER_OBSTACLES = 'ZAW'
# 网格分辨率（米/格）
RESOLUTION = 0.5
# DXF 单位 -> 米 的比例（你已确认单位为米，所以设为 1.0）
SCALE = 1.0
# 智能体半径（米），用于膨胀障碍以考虑体积；设 0 表示不膨胀
AGENT_RADIUS = 0.0
# 是否生成 ROS 风格 map.pgm/map.yaml
GENERATE_ROS_MAP = True
# ---------------------------------------------------------------------

# 依赖检查与导入
missing = []
try:
    import ezdxf
except Exception:
    missing.append('ezdxf')
try:
    from shapely.geometry import Polygon, Point, LineString, MultiPolygon
    from shapely.ops import unary_union
except Exception:
    missing.append('shapely')
try:
    import cv2
except Exception:
    missing.append('opencv-python (cv2)')
try:
    import matplotlib.pyplot as plt
except Exception:
    missing.append('matplotlib')
try:
    import numpy as np
    from PIL import Image as PILImage
except Exception:
    missing.append('numpy/Pillow')

if missing:
    raise RuntimeError('缺少依赖: ' + ', '.join(missing) + '. 请安装并重试 (pip install ' + ' '.join([m.split()[0] for m in missing]) + ')')

# ------------------- 工具函数 -------------------

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def entity_to_shapely(entity, scale=1.0):
    et = entity.dxftype()
    try:
        if et in ('LWPOLYLINE', 'POLYLINE'):
            pts = []
            if hasattr(entity, 'get_points'):
                for p in entity.get_points():
                    x, y = p[0] * scale, p[1] * scale
                    pts.append((x, y))
            elif hasattr(entity, 'points'):
                for p in entity.points():
                    x, y = p[0] * scale, p[1] * scale
                    pts.append((x, y))
            if len(pts) >= 3 and (getattr(entity, 'closed', False) or pts[0] == pts[-1]):
                return Polygon(pts)
            else:
                if len(pts) >= 2:
                    return LineString(pts)
                else:
                    return None
        elif et == 'HATCH':
            polys = []
            try:
                for path in entity.paths:
                    coords = []
                    if hasattr(path, 'vertices'):
                        for v in path.vertices:
                            x, y = v.x * scale, v.y * scale
                            coords.append((x, y))
                    if len(coords) >= 3:
                        polys.append(Polygon(coords))
            except Exception:
                pass
            if len(polys) == 1:
                return polys[0]
            elif len(polys) > 1:
                return unary_union(polys)
            else:
                return None
        elif et == 'CIRCLE':
            c = entity.dxf.center
            r = entity.dxf.radius * scale
            return Point(c.x * scale, c.y * scale).buffer(r)
        elif et == 'ELLIPSE':
            try:
                center = entity.dxf.center
                major = entity.dxf.major_axis
                a = (major[0] ** 2 + major[1] ** 2) ** 0.5 * scale
                return Point(center[0] * scale, center[1] * scale).buffer(a)
            except Exception:
                return None
        else:
            return None
    except Exception:
        return None


def collect_layer_polygons(doc, layer_name, scale=1.0):
    msp = doc.modelspace()
    geoms = []
    for e in msp:
        try:
            layer = e.dxf.layer
        except Exception:
            layer = None
        if layer != layer_name:
            continue
        geom = entity_to_shapely(e, scale=scale)
        if geom is None:
            continue
        if isinstance(geom, (Polygon, MultiPolygon)):
            geoms.append(geom)
    return geoms


def polygons_to_union(polys):
    if len(polys) == 0:
        return None
    return unary_union(polys)


def polylist_to_raster(polygons, bounds, resolution, out_shape=None):
    minx, miny, maxx, maxy = bounds
    width_m = maxx - minx
    height_m = maxy - miny
    W = int(np.ceil(width_m / resolution)) if out_shape is None else out_shape[1]
    H = int(np.ceil(height_m / resolution)) if out_shape is None else out_shape[0]
    if W <= 0:
        W = 1
    if H <= 0:
        H = 1
    img = PILImage.new('L', (W, H), 0)
    draw = ImageDraw.Draw(img)

    def world_to_pixel_coords(xy):
        pix = []
        for x, y in xy:
            px = (x - minx) / resolution
            py = (y - miny) / resolution
            pix.append((px, H - 1 - py))
        return pix

    if polygons is None:
        arr = np.array(img)
        return (arr > 0).astype(np.uint8), {'minx': minx, 'miny': miny, 'resolution': resolution, 'width': W, 'height': H}

    if isinstance(polygons, (Polygon, MultiPolygon)):
        polys_iter = [polygons] if isinstance(polygons, Polygon) else list(polygons.geoms)
    else:
        polys_iter = polygons

    for poly in polys_iter:
        if poly.is_empty:
            continue
        if isinstance(poly, Polygon):
            exterior = world_to_pixel_coords(list(poly.exterior.coords))
            draw.polygon(exterior, fill=255)
            for interior in poly.interiors:
                interior_px = world_to_pixel_coords(list(interior.coords))
                draw.polygon(interior_px, fill=0)
        else:
            try:
                for p in poly:
                    if isinstance(p, Polygon):
                        exterior = world_to_pixel_coords(list(p.exterior.coords))
                        draw.polygon(exterior, fill=255)
                        for interior in p.interiors:
                            interior_px = world_to_pixel_coords(list(interior.coords))
                            draw.polygon(interior_px, fill=0)
            except Exception:
                continue

    arr = np.array(img)
    grid = (arr > 0).astype(np.uint8)
    transform = {'minx': minx, 'miny': miny, 'resolution': resolution, 'width': W, 'height': H}
    return grid, transform


# ------------------- 主处理流程 -------------------

def build_grids_from_dxf(dxf_path,
                         layer_walls=LAYER_WALLS,
                         layer_doors=LAYER_DOORS,
                         layer_stairs=LAYER_STAIRS,
                         layer_obstacles=LAYER_OBSTACLES,
                         resolution=RESOLUTION,
                         scale=SCALE,
                         agent_radius=AGENT_RADIUS,
                         outdir=OUTDIR):
    ensure_dir(outdir)

    doc = ezdxf.readfile(dxf_path)

    walls_polys = collect_layer_polygons(doc, layer_walls, scale=scale)
    doors_polys = collect_layer_polygons(doc, layer_doors, scale=scale)
    stairs_polys = collect_layer_polygons(doc, layer_stairs, scale=scale)
    zaw_polys = collect_layer_polygons(doc, layer_obstacles, scale=scale)

    walls_union = polygons_to_union(walls_polys) if walls_polys else None
    doors_union = polygons_to_union(doors_polys) if doors_polys else None
    stairs_union = polygons_to_union(stairs_polys) if stairs_polys else None
    zaw_union = polygons_to_union(zaw_polys) if zaw_polys else None

    all_bounds = []
    for geom in [walls_union, doors_union, stairs_union, zaw_union]:
        if geom is not None:
            b = geom.bounds
            all_bounds.append(b)
    if len(all_bounds) == 0:
        raise RuntimeError("未找到任何指定图层中的几何，请检查图层名称和 DXF 内容。")
    minx = min(b[0] for b in all_bounds)
    miny = min(b[1] for b in all_bounds)
    maxx = max(b[2] for b in all_bounds)
    maxy = max(b[3] for b in all_bounds)
    pad = max(agent_radius * 2, resolution * 5)
    bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)

    obstacles = None
    if walls_union is not None and zaw_union is not None:
        obstacles = walls_union.union(zaw_union)
    elif walls_union is not None:
        obstacles = walls_union
    elif zaw_union is not None:
        obstacles = zaw_union

    if obstacles is not None and doors_union is not None:
        try:
            obstacles = obstacles.difference(doors_union)
        except Exception:
            obstacles = obstacles.difference(doors_union.buffer(1e-9))

    occ_grid, transform = polylist_to_raster(obstacles, bounds, resolution)
    exits_grid, _ = polylist_to_raster(doors_union, bounds, resolution)
    stairs_grid, _ = polylist_to_raster(stairs_union, bounds, resolution)

    if agent_radius is not None and agent_radius > 1e-6:
        r_pix = int(np.ceil(agent_radius / resolution))
        if r_pix > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pix + 1, 2 * r_pix + 1))
            occ_img = (occ_grid * 255).astype('uint8')
            occ_dil = cv2.dilate(occ_img, kernel, iterations=1)
            occ_grid = (occ_dil > 127).astype(np.uint8)
        else:
            occ_grid = occ_grid.copy()
    else:
        occ_grid = occ_grid.copy()

    occ_grid[exits_grid == 1] = 0

    stairs_mask = stairs_grid.copy()
    stairs_mask[occ_grid == 1] = 0

    np.save(os.path.join(outdir, 'occupancy_grid.npy'), occ_grid)
    np.save(os.path.join(outdir, 'exits_mask.npy'), exits_grid)
    np.save(os.path.join(outdir, 'stairs_mask.npy'), stairs_mask)
    with open(os.path.join(outdir, 'transform.json'), 'w') as f:
        json.dump(transform, f, indent=2, ensure_ascii=False)

    H, W = occ_grid.shape
    vis = np.ones((H, W, 3), dtype=np.uint8) * 255
    vis[occ_grid == 1] = np.array([0, 0, 0], dtype=np.uint8)
    vis[np.logical_and(stairs_mask == 1, occ_grid == 0)] = np.array([30, 144, 255], dtype=np.uint8)
    vis[np.logical_and(exits_grid == 1, occ_grid == 0)] = np.array([50, 205, 50], dtype=np.uint8)

    img = PILImage.fromarray(vis)
    img = img.resize((W * 2, H * 2), PILImage.NEAREST)
    img.save(os.path.join(outdir, 'occupancy_visual.png'))

    if GENERATE_ROS_MAP:
        try:
            pgm = (1 - occ_grid) * 255
            im = PILImage.fromarray(pgm.astype(np.uint8))
            im.save(os.path.join(outdir, 'map.pgm'))
            yaml_txt = f"""image: map.pgm
resolution: {transform['resolution']}
origin: [{transform['minx']}, {transform['miny']}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
"""
            with open(os.path.join(outdir, 'map.yaml'), 'w') as f:
                f.write(yaml_txt)
        except Exception:
            pass

    print('保存到：', outdir)
    print('grid shape:', occ_grid.shape)
    return {'occ': os.path.join(outdir, 'occupancy_grid.npy'),
            'exits': os.path.join(outdir, 'exits_mask.npy'),
            'stairs': os.path.join(outdir, 'stairs_mask.npy'),
            'visual': os.path.join(outdir, 'occupancy_visual.png')}


# ------------------- 直接运行 -------------------
if __name__ == '__main__':
    print('输入 DXF:', INPUT_DXF)
    print('输出目录:', OUTDIR)
    print('分辨率 (m/格):', RESOLUTION)
    print('图层设置: walls=%s, doors=%s, stairs=%s, obstacles=%s' % (LAYER_WALLS, LAYER_DOORS, LAYER_STAIRS, LAYER_OBSTACLES))
    out = build_grids_from_dxf(INPUT_DXF,
                               layer_walls=LAYER_WALLS,
                               layer_doors=LAYER_DOORS,
                               layer_stairs=LAYER_STAIRS,
                               layer_obstacles=LAYER_OBSTACLES,
                               resolution=RESOLUTION,
                               scale=SCALE,
                               agent_radius=AGENT_RADIUS,
                               outdir=OUTDIR)
    print('完成。输出文件位于：')
    for k, v in out.items():
        print(k, ':', v)
