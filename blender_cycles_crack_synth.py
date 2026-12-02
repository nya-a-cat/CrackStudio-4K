"""
True-3D Fractured Concrete Mesh + Real Blender 4.2 Cycles OptiX PBR Shader & Plane-ID GT Generator.

Runs inside Blender 4.2.7 LTS (`blender --background --python blender_cycles_crack_synth.py -- ...`):
  1. Constructs an actual 512x512 (~522K triangles) 3D concrete slab mesh in meters (0.042m = 42mm)
     with exact per-quad 3D plane identity:
       - Material 0 (Mat_IntactTopPlane, GT=0): Unbroken outer concrete top plane AND intact top
         planes of rigidly sunk/tilted 3D polygonal detached concrete islands (+ 3D air-void pits).
       - Material 1 (Mat_FreshFracture, GT=1): Steep unchipped 3D cliff walls, sunlit chipped mortar
         bevel facets, concave fractured spall craters, Voronoi island trenches, & 2-7px hairline grooves.
  2. Real Cycles Principled BSDF Node Shaders + Nishita Physical Sun/Sky Multi-Bounce Path Tracing
     on NVIDIA OptiX RT Cores (Tesla T4):
       - Real 12MP concrete slab UV textures + 3D procedural Voronoi/Noise aggregate & mortar crystal bump
       - Spatially varying GGX microfacet roughness, subsurface scattering on bright chipped mortar
       - Real 3D loose crack debris crumbs, real 3D hovering white hairs/fibers (casting shadows),
         and real 12MP 3D dry-grass corner alpha cards!
  3. Renders two perfectly aligned passes from the exact same tilted 3D perspective camera:
       - Beauty RGB (OptiX multi-bounce GI + OptiX hardware denoiser)
       - Exact 3D Plane-ID GT Mask (1-sample Raw Emission, zero AA, hairs hidden -> pixel-perfect Red/Blue GT!).
"""
import argparse
import math
import os
import sys
import time

import bpy
import cv2
import numpy as np
from scipy.spatial import cKDTree


def parse_blender_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="/content/cycles_preview")
    parser.add_argument("--tex_dir", default="/content/hr_tex_bank")
    parser.add_argument("--num_samples", type=int, default=6)
    parser.add_argument("--views_per_slab", type=int, default=2)
    parser.add_argument("--res", type=int, default=640)
    parser.add_argument("--spp", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--drive_dir", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preview", action="store_true")
    return parser.parse_args(argv)


def setup_cycles_optix(scene, res: int, spp: int):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    # Prefer OPTIX (hardware RT cores on T4), fallback to CUDA
    chosen = "CUDA"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                chosen = backend
                break
        except Exception:
            continue
    for d in prefs.devices:
        d.use = (d.type == chosen)
    print(f"[Cycles] Using GPU backend: {chosen}")

    scene.cycles.device = "GPU"
    scene.cycles.samples = spp
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.038
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.sample_clamp_indirect = 6.0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    try:
        scene.cycles.denoising_use_gpu = True
    except Exception:
        pass

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def build_world_nishita(scene):
    world = bpy.data.worlds.new("ConcreteWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg_n = nt.nodes.new("ShaderNodeBackground")
    hsv_w = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_w.inputs["Saturation"].default_value = 0.30  # Neutral overcast/outdoor concrete daylight (no orange cast!)
    sky_n = nt.nodes.new("ShaderNodeTexSky")
    sky_n.sky_type = "NISHITA"
    sky_n.sun_disc = True
    sky_n.sun_elevation = math.radians(45.0)
    sky_n.sun_rotation = 0.0
    sky_n.sun_size = math.radians(3.0)
    sky_n.sun_intensity = 1.0
    sky_n.air_density = 0.85
    sky_n.dust_density = 0.50
    sky_n.ozone_density = 1.0

    bg_n.inputs["Strength"].default_value = 0.018
    nt.links.new(sky_n.outputs["Color"], hsv_w.inputs["Color"])
    nt.links.new(hsv_w.outputs["Color"], bg_n.inputs["Color"])
    nt.links.new(bg_n.outputs["Background"], out_n.inputs["Surface"])
    return world, sky_n, bg_n, hsv_w


def _link_mix_rgba(nt, fac_sock, col_a, col_b, blend_type="MIX"):
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    if isinstance(fac_sock, (int, float)):
        mix.inputs[0].default_value = float(fac_sock)
    else:
        nt.links.new(fac_sock, mix.inputs[0])
    if isinstance(col_a, tuple):
        mix.inputs[6].default_value = col_a
    else:
        nt.links.new(col_a, mix.inputs[6])
    if isinstance(col_b, tuple):
        mix.inputs[7].default_value = col_b
    else:
        nt.links.new(col_b, mix.inputs[7])
    return mix.outputs[2]


def build_pbr_materials():
    """Build real Cycles Principled BSDF concrete shader library + Raw GT Emission shaders."""
    # 1. Intact Top Concrete Plane Shader (GT = 0)
    mat_top = bpy.data.materials.new("Mat_IntactTopPlane")
    mat_top.use_nodes = True
    nt = mat_top.node_tree
    nt.nodes.clear()

    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    img_top = nt.nodes.new("ShaderNodeTexImage")
    hsv_top = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_top.inputs["Saturation"].default_value = 1.0
    hsv_top.inputs["Value"].default_value = 1.0

    # Micro-grain roughness & concrete pore bump
    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 420.0
    noise_fine.inputs["Detail"].default_value = 10.0
    noise_fine.inputs["Roughness"].default_value = 0.65

    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(img_top.outputs["Color"], rgb2bw.inputs["Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.78
    rough_map.inputs["To Max"].default_value = 0.94

    # Mix photo micro-relief + 3D fine grain noise for physically realistic surface micro-bump
    math_b = nt.nodes.new("ShaderNodeMath")
    math_b.operation = "MULTIPLY_ADD"
    math_b.inputs[1].default_value = 0.65
    nt.links.new(rgb2bw.outputs["Val"], math_b.inputs[0])
    math_b2 = nt.nodes.new("ShaderNodeMath")
    math_b2.operation = "MULTIPLY"
    math_b2.inputs[1].default_value = 0.35
    nt.links.new(noise_fine.outputs["Fac"], math_b2.inputs[0])
    nt.links.new(math_b2.outputs["Value"], math_b.inputs[2])

    bump_top = nt.nodes.new("ShaderNodeBump")
    bump_top.inputs["Strength"].default_value = 0.16
    bump_top.inputs["Distance"].default_value = 0.00018

    nt.links.new(tex_coord.outputs["UV"], img_top.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], noise_fine.inputs["Vector"])
    nt.links.new(img_top.outputs["Color"], hsv_top.inputs["Color"])
    nt.links.new(hsv_top.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise_fine.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["IOR"].default_value = 1.48
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    nt.links.new(math_b.outputs["Value"], bump_top.inputs["Height"])
    nt.links.new(bump_top.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    # 2. Freshly Fractured Concrete / Chipped Mortar Bevel / Spall Crater Shader (GT = 1)
    mat_frac = bpy.data.materials.new("Mat_FreshFracture")
    mat_frac.use_nodes = True
    ntf = mat_frac.node_tree
    ntf.nodes.clear()

    out_f = ntf.nodes.new("ShaderNodeOutputMaterial")
    bsdf_f = ntf.nodes.new("ShaderNodeBsdfPrincipled")
    tc_f = ntf.nodes.new("ShaderNodeTexCoord")
    img_f = ntf.nodes.new("ShaderNodeTexImage")
    hsv_f = ntf.nodes.new("ShaderNodeHueSaturation")
    ntf.links.new(tc_f.outputs["UV"], img_f.inputs["Vector"])
    ntf.links.new(img_f.outputs["Color"], hsv_f.inputs["Color"])

    # Read 3D vertex attributes (bevel_w, pit_w, hair_w)
    attr_bev = ntf.nodes.new("ShaderNodeAttribute")
    attr_bev.attribute_name = "bevel_w"
    attr_pit = ntf.nodes.new("ShaderNodeAttribute")
    attr_pit.attribute_name = "pit_w"
    attr_hair = ntf.nodes.new("ShaderNodeAttribute")
    attr_hair.attribute_name = "hair_w"

    # 3D Procedural Crushed Aggregate Voronoi + High-Freq Multifractal Rock Cleavage Noise!
    vor_agg = ntf.nodes.new("ShaderNodeTexVoronoi")
    vor_agg.feature = "F1"
    vor_agg.inputs["Scale"].default_value = 1400.0
    ntf.links.new(tc_f.outputs["Object"], vor_agg.inputs["Vector"])

    noise_rock = ntf.nodes.new("ShaderNodeTexNoise")
    noise_rock.inputs["Scale"].default_value = 550.0
    noise_rock.inputs["Detail"].default_value = 14.0
    noise_rock.inputs["Roughness"].default_value = 0.78
    ntf.links.new(tc_f.outputs["Object"], noise_rock.inputs["Vector"])

    # Base fracture color: rugged broken concrete interior (cool-neutral dark grey aggregate + quartz specks)
    col_agg_dark = _link_mix_rgba(ntf, 0.35, hsv_f.outputs["Color"], (0.09, 0.09, 0.09, 1.0))
    col_agg_light = _link_mix_rgba(ntf, 0.22, hsv_f.outputs["Color"], (0.48, 0.47, 0.46, 1.0))
    col_fracture_wall = _link_mix_rgba(ntf, vor_agg.outputs["Distance"], col_agg_dark, col_agg_light)

    # Fresh sunlit chipped bevel mortar color (vivid bright chalky-white & warm-beige mortar!)
    col_mortar_bright = _link_mix_rgba(ntf, 0.78, hsv_f.outputs["Color"], (0.95, 0.92, 0.84, 1.0))
    col_bevel = _link_mix_rgba(ntf, vor_agg.outputs["Distance"], col_mortar_bright, (0.99, 0.97, 0.91, 1.0))
    # Warm-beige shallow spall crater mortar (matches real warm-tan recessed spall shelves!)
    col_spall_warm = _link_mix_rgba(ntf, 0.58, hsv_f.outputs["Color"], (0.72, 0.66, 0.54, 1.0))

    # Hairline micro-crevice interior (realistic dark gray fracture canyon -> -30..-100 gray drop!)
    col_hair = _link_mix_rgba(ntf, 0.48, hsv_f.outputs["Color"], (0.04, 0.04, 0.04, 1.0))

    # Blend: wall -> warm spall crater (pit_w) -> bright chipped bevel (bevel_w) -> hairline (hair_w)
    col_mix0 = _link_mix_rgba(ntf, attr_pit.outputs["Fac"], col_fracture_wall, col_spall_warm)
    col_mix1 = _link_mix_rgba(ntf, attr_bev.outputs["Fac"], col_mix0, col_bevel)
    col_final = _link_mix_rgba(ntf, attr_hair.outputs["Fac"], col_mix1, col_hair)
    ntf.links.new(col_final, bsdf_f.inputs["Base Color"])

    # Roughness & subtle crystalline subsurface on fresh chipped bevels
    rmap_f = ntf.nodes.new("ShaderNodeMapRange")
    rmap_f.inputs["From Min"].default_value = 0.2
    rmap_f.inputs["From Max"].default_value = 0.8
    rmap_f.inputs["To Min"].default_value = 0.78
    rmap_f.inputs["To Max"].default_value = 0.96
    ntf.links.new(noise_rock.outputs["Fac"], rmap_f.inputs["Value"])
    ntf.links.new(rmap_f.outputs["Result"], bsdf_f.inputs["Roughness"])
    bsdf_f.inputs["IOR"].default_value = 1.50
    bsdf_f.inputs["Specular IOR Level"].default_value = 0.25

    sss_mul = ntf.nodes.new("ShaderNodeMath")
    sss_mul.operation = "MULTIPLY"
    sss_mul.inputs[1].default_value = 0.05
    ntf.links.new(attr_bev.outputs["Fac"], sss_mul.inputs[0])
    ntf.links.new(sss_mul.outputs["Value"], bsdf_f.inputs["Subsurface Weight"])
    bsdf_f.inputs["Subsurface Scale"].default_value = 0.0003

    # Gritty high-frequency fractured rock micro-bump (eliminates clay/plastic sheen!)
    m_bump = ntf.nodes.new("ShaderNodeMath")
    m_bump.operation = "MULTIPLY_ADD"
    m_bump.inputs[1].default_value = 0.65
    ntf.links.new(noise_rock.outputs["Fac"], m_bump.inputs[0])
    m_bump2 = ntf.nodes.new("ShaderNodeMath")
    m_bump2.operation = "MULTIPLY"
    m_bump2.inputs[1].default_value = 0.35
    ntf.links.new(vor_agg.outputs["Distance"], m_bump2.inputs[0])
    ntf.links.new(m_bump2.outputs["Value"], m_bump.inputs[2])

    bump_f = ntf.nodes.new("ShaderNodeBump")
    bump_f.inputs["Strength"].default_value = 0.88
    bump_f.inputs["Distance"].default_value = 0.00065
    ntf.links.new(m_bump.outputs["Value"], bump_f.inputs["Height"])
    ntf.links.new(bump_f.outputs["Normal"], bsdf_f.inputs["Normal"])
    ntf.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    # 3. 3D White Hair/Fiber Material (casts real shadows in Beauty pass, hidden in GT pass)
    mat_fiber = bpy.data.materials.new("Mat_WhiteFiber")
    mat_fiber.use_nodes = True
    ntw = mat_fiber.node_tree
    bsdf_w = ntw.nodes.get("Principled BSDF")
    bsdf_w.inputs["Base Color"].default_value = (0.94, 0.93, 0.90, 1.0)
    bsdf_w.inputs["Roughness"].default_value = 0.35
    bsdf_w.inputs["Subsurface Weight"].default_value = 0.25

    # 3b. 3D Exposed Aggregate Stone Pebble Material (wedged inside crack mouths -> GT=1!)
    mat_pebble = bpy.data.materials.new("Mat_StonePebble")
    mat_pebble.use_nodes = True
    ntp = mat_pebble.node_tree
    bsdf_p = ntp.nodes.get("Principled BSDF")
    bsdf_p.inputs["Base Color"].default_value = (0.48, 0.43, 0.36, 1.0)
    bsdf_p.inputs["Roughness"].default_value = 0.68
    bsdf_p.inputs["Specular IOR Level"].default_value = 0.35
    n_peb = ntp.nodes.new("ShaderNodeTexNoise")
    n_peb.inputs["Scale"].default_value = 280.0
    n_peb.inputs["Detail"].default_value = 10.0
    b_peb = ntp.nodes.new("ShaderNodeBump")
    b_peb.inputs["Strength"].default_value = 0.38
    b_peb.inputs["Distance"].default_value = 0.0004
    ntp.links.new(n_peb.outputs["Fac"], b_peb.inputs["Height"])
    ntp.links.new(b_peb.outputs["Normal"], bsdf_p.inputs["Normal"])

    # 4. 3D Alpha-Cutout Dry Grass Corner Card Material (casts real grass shadows onto concrete!)
    mat_grass = bpy.data.materials.new("Mat_DryGrassCard")
    mat_grass.use_nodes = True
    ntg = mat_grass.node_tree
    ntg.nodes.clear()
    out_g = ntg.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = ntg.nodes.new("ShaderNodeMixShader")
    transp = ntg.nodes.new("ShaderNodeBsdfTransparent")
    bsdf_g = ntg.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_g.inputs["Roughness"].default_value = 0.72
    img_g = ntg.nodes.new("ShaderNodeTexImage")
    ntg.links.new(img_g.outputs["Color"], bsdf_g.inputs["Base Color"])
    ntg.links.new(img_g.outputs["Alpha"], mix_sh.inputs["Fac"])
    ntg.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    ntg.links.new(bsdf_g.outputs["BSDF"], mix_sh.inputs[2])
    ntg.links.new(mix_sh.outputs["Shader"], out_g.inputs["Surface"])

    # 5. Raw Emission GT Materials (Pass 2: exact 3D plane-vs-fracture pixel-perfect GT!)
    mat_gt0 = bpy.data.materials.new("Mat_GT_Zero")
    mat_gt0.use_nodes = True
    nt0 = mat_gt0.node_tree
    nt0.nodes.clear()
    em0 = nt0.nodes.new("ShaderNodeEmission")
    em0.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    em0.inputs["Strength"].default_value = 1.0
    o0 = nt0.nodes.new("ShaderNodeOutputMaterial")
    nt0.links.new(em0.outputs["Emission"], o0.inputs["Surface"])

    mat_gt1 = bpy.data.materials.new("Mat_GT_One")
    mat_gt1.use_nodes = True
    nt1 = mat_gt1.node_tree
    nt1.nodes.clear()
    em1 = nt1.nodes.new("ShaderNodeEmission")
    em1.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    em1.inputs["Strength"].default_value = 1.0
    o1 = nt1.nodes.new("ShaderNodeOutputMaterial")
    nt1.links.new(em1.outputs["Emission"], o1.inputs["Surface"])

    # Alpha-tested GT=0 for grass blades only (transparent background passes slab GT through!)
    mat_grass_gt0 = bpy.data.materials.new("Mat_Grass_GT0")
    mat_grass_gt0.use_nodes = True
    ntgg = mat_grass_gt0.node_tree
    ntgg.nodes.clear()
    ogg = ntgg.nodes.new("ShaderNodeOutputMaterial")
    mgg = ntgg.nodes.new("ShaderNodeMixShader")
    tgg = ntgg.nodes.new("ShaderNodeBsdfTransparent")
    egg = ntgg.nodes.new("ShaderNodeEmission")
    egg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    igg = ntgg.nodes.new("ShaderNodeTexImage")
    gt_thr = ntgg.nodes.new("ShaderNodeMath")
    gt_thr.operation = "GREATER_THAN"
    gt_thr.inputs[1].default_value = 0.35
    ntgg.links.new(igg.outputs["Alpha"], gt_thr.inputs[0])
    ntgg.links.new(gt_thr.outputs["Value"], mgg.inputs["Fac"])
    ntgg.links.new(tgg.outputs["BSDF"], mgg.inputs[1])
    ntgg.links.new(egg.outputs["Emission"], mgg.inputs[2])
    ntgg.links.new(mgg.outputs["Shader"], ogg.inputs["Surface"])

    return {
        "top": mat_top, "img_top": img_top, "hsv_top": hsv_top,
        "frac": mat_frac, "img_frac": img_f, "hsv_frac": hsv_f,
        "fiber": mat_fiber,
        "pebble": mat_pebble, "bsdf_pebble": bsdf_p,
        "grass": mat_grass, "img_grass": img_g,
        "grass_gt0": mat_grass_gt0, "img_grass_gt0": igg,
        "gt0": mat_gt0, "gt1": mat_gt1,
    }


def _midpoint_displace(p0, p1, n_iters=6, roughness=0.22, rng=None):
    pts = np.array([p0, p1], dtype=np.float32)
    for it in range(n_iters):
        new_pts = [pts[0]]
        sc = roughness * (0.58 ** it)
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            d = b - a
            sl = float(np.hypot(d[0], d[1]))
            mid = 0.5 * (a + b)
            if sl > 1e-3:
                nx, ny = -d[1] / sl, d[0] / sl
                mid = mid + np.array([nx, ny], dtype=np.float32) * float(rng.normal(0.0, sc * sl))
            new_pts.append(mid)
            new_pts.append(b)
        pts = np.asarray(new_pts, dtype=np.float32)
    return pts


def _resample(pts, step=4.0):
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = float(cum[-1])
    if tot < step:
        return pts
    sg = np.linspace(0.0, tot, max(4, int(round(tot / step)) + 1))
    return np.stack([np.interp(sg, cum, pts[:, 0]), np.interp(sg, cum, pts[:, 1])], axis=1).astype(np.float32)


def _noise1d(n, sigma, rng):
    arr = rng.normal(0.0, 1.0, size=(1, n)).astype(np.float32)
    sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=0.1)[0]
    return sm / max(float(sm.std()), 1e-6)


def _noise2d(N, sigma, rng):
    if sigma >= 6.0:
        ds = 4
        arr = rng.normal(0.0, 1.0, size=(N // ds, N // ds)).astype(np.float32)
        sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma / ds, sigmaY=sigma / ds)
        sm = cv2.resize(sm, (N, N), interpolation=cv2.INTER_LINEAR)
    else:
        arr = rng.normal(0.0, 1.0, size=(N, N)).astype(np.float32)
        sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return sm / max(float(sm.std()), 1e-6)


def _pick_endpoints(N, rng):
    ea = int(rng.integers(0, 4))
    eb = (ea + int(rng.choice([1, 2, 3]))) % 4

    def _pt(e):
        u = float(rng.uniform(0.15 * N, 0.85 * N))
        if e == 0: return np.array([u, 0.0], dtype=np.float32)
        if e == 1: return np.array([float(N - 1), u], dtype=np.float32)
        if e == 2: return np.array([u, float(N - 1)], dtype=np.float32)
        return np.array([0.0, u], dtype=np.float32)

    p0, p1 = _pt(ea), _pt(eb)
    while np.hypot(*(p1 - p0)) < 0.62 * N:
        eb = (ea + 2) % 4
        p1 = _pt(eb)
    return p0, p1


def _rasterize_ribbon(N, pts, hw_px, warp_x, warp_y):
    msk = np.zeros((N, N), dtype=np.uint8)
    for i in range(len(pts) - 1):
        p0 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
        p1 = (int(round(pts[i + 1, 0])), int(round(pts[i + 1, 1])))
        w_px = max(1, int(round(float(hw_px[i] + hw_px[i + 1]))))
        cv2.line(msk, p0, p1, 255, thickness=w_px, lineType=cv2.LINE_8)
    if float(hw_px.mean()) >= 2.2:
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
        amp = min(1.4, 0.14 * float(hw_px.mean()))
        msk = cv2.remap(msk, np.clip(xx + amp * warp_x, 0, N - 1), np.clip(yy + amp * warp_y, 0, N - 1), cv2.INTER_NEAREST)
    core = msk > 127
    if not core.any():
        return core, np.zeros((N, N), dtype=np.float32)
    return core, cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)


def build_3d_slab_field(N: int, slab_mm: float, sun_azim: float, mode: str, rng: np.random.Generator):
    """Build exact 3D vertex heights z_mm(N,N), plane_id(N,N) (0=outer intact top plane, >0=island ID, -1=fracture),
    plus shader attributes (bevel_w, pit_w, hair_w) and loose debris crumb positions."""
    px_mm = slab_mm / float(N - 1)
    s_fac = 0.08 / px_mm  # normalized relative to 42mm/512 = 0.082 mm/vert

    z_mm = np.zeros((N, N), dtype=np.float32)
    # plane_id: 0 = intact outer slab plane (GT=0), 1..K = distinct detached concrete islands (GT=0 on their top plane!), -1 = exposed fracture/bevel/cavity (GT=1)
    plane_id = np.zeros((N, N), dtype=np.int32)
    bevel_w = np.zeros((N, N), dtype=np.float32)
    pit_w = np.zeros((N, N), dtype=np.float32)
    hair_w = np.zeros((N, N), dtype=np.float32)

    if mode == "pure_negative":
        # Add 2-5 realistic 3D air-void pits directly into intact top plane (plane_id stays 0 -> GT=0!)
        for _ in range(int(rng.integers(2, 6))):
            rad_px = float(rng.uniform(0.35, 1.35)) / px_mm
            pad = int(max(6, rad_px * 2.0))
            if pad * 2 + 12 < N:
                py, px = int(rng.integers(pad + 6, N - pad - 6)), int(rng.integers(pad + 6, N - pad - 6))
                yy, xx = np.mgrid[py - pad : py + pad + 1, px - pad : px + pad + 1].astype(np.float32)
                d = np.hypot(xx - px, yy - py)
                z_mm[py - pad : py + pad + 1, px - pad : px + pad + 1] -= float(rng.uniform(0.5, 1.6)) * np.clip(1.0 - (d / max(rad_px, 1.0)) ** 2, 0.0, 1.0)
        return z_mm, plane_id, bevel_w, pit_w, hair_w, []

    w_x = _noise2d(N, 20.0 * s_fac, rng)
    w_y = _noise2d(N, 20.0 * s_fac, rng)
    e_x = _noise2d(N, 7.5 * s_fac, rng)
    e_y = _noise2d(N, 7.5 * s_fac, rng)
    n_scal = _noise2d(N, 22.0 * s_fac, rng)
    rock_fbm = (
        0.35 * _noise2d(N, max(1.8, 3.5 * s_fac), rng)
        + 0.40 * _noise2d(N, max(3.5, 8.5 * s_fac), rng)
        + 0.25 * _noise2d(N, max(7.0, 18.0 * s_fac), rng)
    ).astype(np.float32)

    main_core = np.zeros((N, N), dtype=bool)
    spall_pit = np.zeros((N, N), dtype=bool)
    pts = None
    n_pts = 0
    crumb_locs = []
    next_island_id = 1

    # 1. Primary 3D fracture canyon (steep cliffs + textured floor)
    if mode != "hairline_only":
        p0, p1 = _pick_endpoints(N, rng)
        pts = _resample(_midpoint_displace(p0, p1, n_iters=6, roughness=float(rng.uniform(0.16, 0.25)), rng=rng), step=max(2.5, 4.5 * s_fac))
        n_pts = len(pts)

        hw_mm_base = float(rng.uniform(0.45, 1.40))
        hw_mm_amp = float(rng.uniform(0.14, 0.40))
        w_mod = _noise1d(n_pts, max(4.0, n_pts * 0.08), rng)
        w_jag = _noise1d(n_pts, 2.0, rng)
        hw_px = np.clip((hw_mm_base + hw_mm_amp * w_mod + 0.09 * w_jag) / px_mm, 2.2 * s_fac, 28.0 * s_fac)

        main_core, dist_in = _rasterize_ribbon(N, pts, hw_px, e_x, e_y)
        plane_id[main_core] = -1
        max_d = max(float(dist_in.max()), 2.0)
        u_in = np.clip(dist_in / (0.55 * max_d), 0.0, 1.0)
        # Mix of deep black canyons (65%) and shallow grey-bottomed fractured floors (35% -> prevents mid-crack breaks!)
        depth_mm = float(rng.uniform(1.5, 3.4)) if rng.random() < 0.35 else float(rng.uniform(4.8, 9.5))
        z_main = -depth_mm * (0.45 + 0.55 * (u_in ** 0.45)) + 0.35 * rock_fbm * (0.3 + 0.7 * u_in)
        z_mm = np.where(main_core, np.minimum(z_mm, z_main), z_mm)

        # Sample 3-7 loose crumbs + 1-3 prominent exposed wedged aggregate pebbles along main crack!
        for c_k in range(int(rng.integers(4, 9))):
            ci = int(rng.integers(max(2, n_pts // 8), max(3, (7 * n_pts) // 8)))
            is_pebble = (c_k < 2) and (rng.random() < 0.65)
            zc = float(rng.uniform(-0.8, 0.05)) if is_pebble else float(z_mm[int(np.clip(pts[ci, 1], 0, N-1)), int(np.clip(pts[ci, 0], 0, N-1))])
            crumb_locs.append((float(pts[ci, 0]), float(pts[ci, 1]), zc, is_pebble))

    # 2. Branching Secondary 3D Hairline Crack Networks (0.10-0.36 mm wide -> 2-7 px at 4032!)
    if mode in ("hairline_only", "hairline_branch") or rng.random() < 0.72:
        n_roots = int(rng.integers(2, 5)) if mode in ("hairline_only", "hairline_branch") else int(rng.integers(1, 3))
        hair_polylines = []
        for r_idx in range(n_roots):
            if pts is not None and n_pts > 10 and (r_idx % 2 == 0 or mode != "hairline_only"):
                idx_s = int(rng.integers(max(3, n_pts // 6), max(4, (5 * n_pts) // 6)))
                start = pts[idx_s].copy()
                t_vec = pts[min(n_pts - 1, idx_s + 2)] - pts[max(0, idx_s - 2)]
                ang0 = float(np.arctan2(t_vec[1], t_vec[0]))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                if rng.random() < 0.28:
                    start += np.array([-math.sin(ang0) * sign, math.cos(ang0) * sign], dtype=np.float32) * float(rng.uniform(4.0, 20.0) * s_fac)
                ang = ang0 + sign * float(rng.uniform(math.radians(28), math.radians(88)))
                blen = float(rng.uniform(140.0, 360.0) * s_fac)
                end = start + np.array([math.cos(ang) * blen, math.sin(ang) * blen], dtype=np.float32)
            else:
                start, end = _pick_endpoints(N, rng)

            bp = _resample(_midpoint_displace(start, end, n_iters=6, roughness=float(rng.uniform(0.20, 0.30)), rng=rng), step=max(2.0, 3.8 * s_fac))
            hair_polylines.append(bp)
            for _ in range(int(rng.integers(1, 3))):
                if len(bp) > 10:
                    bi = int(rng.integers(len(bp) // 5, (4 * len(bp)) // 5))
                    s2 = bp[bi].copy()
                    tv2 = bp[min(len(bp) - 1, bi + 2)] - bp[max(0, bi - 2)]
                    a2 = float(np.arctan2(tv2[1], tv2[0])) + (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(math.radians(32), math.radians(85)))
                    l2 = float(rng.uniform(70.0, 210.0) * s_fac)
                    e2 = s2 + np.array([math.cos(a2) * l2, math.sin(a2) * l2], dtype=np.float32)
                    hair_polylines.append(_resample(_midpoint_displace(s2, e2, n_iters=5, roughness=0.25, rng=rng), step=max(2.0, 3.5 * s_fac)))

        for hp in hair_polylines:
            nh = len(hp)
            taper = np.linspace(1.0, float(rng.uniform(0.45, 0.80)), nh, dtype=np.float32)
            h_hw_mm = float(rng.uniform(0.055, 0.16)) * taper
            h_hw_px = np.clip(h_hw_mm / px_mm, 0.55, 2.5 * s_fac)
            h_core, h_din = _rasterize_ribbon(N, hp, h_hw_px, e_x, e_y)
            h_only = h_core & (~main_core)
            plane_id[h_only] = -1
            hair_w[h_only] = 1.0
            h_prof = np.clip(h_din / max(float(h_din.max()), 1.0), 0.25, 1.0)
            d_mod = np.clip(0.65 + 0.45 * _noise2d(N, max(6.0, 16.0 * s_fac), rng), 0.30, 1.25)
            z_h = -float(rng.uniform(0.28, 0.95)) * d_mod * (0.40 + 0.60 * h_prof)
            z_mm = np.where(h_only, np.minimum(z_mm, z_h), z_mm)

    # 3. True 3D Multi-Fragment Voronoi Spall Clusters (Elongated 5-Island Belts + Oval Spall Craters)
    if (mode == "spall_heavy") or (mode != "hairline_only" and pts is not None and rng.random() < 0.72):
        n_pockets = 2 if (mode == "spall_heavy" and rng.random() < 0.38) else 1
        centers = []
        for p_idx in range(n_pockets):
            lo = int(0.20 * n_pts) if p_idx == 0 else int(0.55 * n_pts)
            hi = int(0.80 * n_pts) if n_pockets == 1 else (int(0.45 * n_pts) if p_idx == 0 else int(0.82 * n_pts))
            if hi <= lo + 2:
                continue
            ci = int(rng.integers(lo, hi))
            cx, cy = float(pts[ci, 0]), float(pts[ci, 1])
            if any(np.hypot(cx - ox, cy - oy) < 160 * s_fac for ox, oy in centers):
                continue
            centers.append((cx, cy))

            tv = pts[min(n_pts - 1, ci + 3)] - pts[max(0, ci - 3)]
            theta = float(np.arctan2(tv[1], tv[0])) + float(rng.uniform(-0.24, 0.24))
            elongated = rng.random() < 0.55
            if elongated:
                major = float(rng.uniform(9.5, 19.0)) / px_mm
                minor = float(rng.uniform(2.6, 5.4)) / px_mm
            else:
                major = float(rng.uniform(7.0, 15.0)) / px_mm
                minor = float(rng.uniform(3.8, 9.0)) / px_mm

            cx += -math.sin(theta) * float(rng.uniform(-0.25 * minor, 0.25 * minor))
            cy += math.cos(theta) * float(rng.uniform(-0.25 * minor, 0.25 * minor))

            pad = int(max(major, minor) + 20 * s_fac)
            bx0, bx1 = max(0, int(cx - pad)), min(N, int(cx + pad + 1))
            by0, by1 = max(0, int(cy - pad)), min(N, int(cy + pad + 1))
            if bx1 <= bx0 + 20 or by1 <= by0 + 20:
                continue

            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            ct, st = math.cos(theta), math.sin(theta)
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            ell_r = np.hypot((u + 8.0 * s_fac * w_x[by0:by1, bx0:bx1]) / major, (v + 6.5 * s_fac * w_y[by0:by1, bx0:bx1]) / minor)
            pocket_reg = ell_r <= 1.0
            if int(pocket_reg.sum()) < int(700 * s_fac * s_fac):
                continue

            n_cells = int(rng.integers(4, 9)) if elongated else int(rng.integers(3, 7))
            seeds = []
            min_sep = float(rng.uniform(2.4, 4.6)) / px_mm
            for _ in range(n_cells * 6):
                su = float(rng.uniform(-0.78 * major, 0.78 * major))
                sv = float(rng.uniform(-0.68 * minor, 0.68 * minor))
                if (su / major) ** 2 + (sv / minor) ** 2 <= 0.76:
                    sx = cx + su * ct - sv * st
                    sy = cy + su * st + sv * ct
                    if not seeds or min(np.hypot(sx - ox, sy - oy) for ox, oy in seeds) > min_sep:
                        seeds.append((sx, sy))
                if len(seeds) >= n_cells:
                    break
            if len(seeds) < 3:
                continue

            pw = np.stack([xx + 6.0 * s_fac * e_x[by0:by1, bx0:bx1], yy + 6.0 * s_fac * e_y[by0:by1, bx0:bx1]], axis=-1).reshape(-1, 2)
            dists, idxs = cKDTree(np.asarray(seeds, dtype=np.float32)).query(pw, k=2)
            d1 = dists[:, 0].reshape(by1 - by0, bx1 - bx0)
            d2 = dists[:, 1].reshape(by1 - by0, bx1 - bx0)
            cid_map = idxs[:, 0].reshape(by1 - by0, bx1 - bx0)

            edge_dist = 0.5 * (d2 - d1)
            d_perim = cv2.distanceTransform(pocket_reg.astype(np.uint8), cv2.DIST_L2, 5)
            gw_in = float(rng.uniform(0.16, 0.58)) / px_mm
            gw_out = float(rng.uniform(0.11, 0.38)) / px_mm
            is_in_g = pocket_reg & (edge_dist <= gw_in)
            is_out_g = pocket_reg & (d_perim <= max(1.8, 2.0 * gw_out))
            is_groove = is_in_g | is_out_g

            pz = z_mm[by0:by1, bx0:bx1]
            ppid = plane_id[by0:by1, bx0:bx1]
            pmain = main_core[by0:by1, bx0:bx1]
            ppit = spall_pit[by0:by1, bx0:bx1]
            ppit_w = pit_w[by0:by1, bx0:bx1]
            phair_w = hair_w[by0:by1, bx0:bx1]
            fbm_sub = rock_fbm[by0:by1, bx0:bx1]

            ang_w = float(rng.uniform(0.0, 2.0 * np.pi))
            wedge = np.clip(0.55 + 0.45 * ((u * math.cos(ang_w) + v * math.sin(ang_w)) / max(major, 1.0)), 0.25, 1.25)

            for cid, (sx, sy) in enumerate(seeds):
                cell_int = pocket_reg & (cid_map == cid) & (~is_groove)
                if int(cell_int.sum()) < int(240 * s_fac * s_fac):
                    is_groove |= pocket_reg & (cid_map == cid)
                    continue
                if rng.random() < 0.76:
                    # True 3D detached concrete island: flat top plane sunk & gently tilted -> unique plane_id > 0 (GT=0!)
                    sink = float(rng.uniform(0.22, 0.90))
                    tx = float(rng.uniform(-0.022, 0.022)) * px_mm
                    ty = float(rng.uniform(-0.022, 0.022)) * px_mm
                    z_isl = np.clip(-sink + tx * (xx - sx) + ty * (yy - sy), -1.3, 0.02)
                    isl_only = cell_int & (~pmain)
                    ppid[isl_only] = next_island_id
                    next_island_id += 1
                    pz[isl_only] = np.minimum(pz[isl_only], z_isl[isl_only])
                else:
                    # Deep concave rough fractured concrete spall crater (plane_id = -1 -> GT=1!)
                    d_in = cv2.distanceTransform(cell_int.astype(np.uint8), cv2.DIST_L2, 5)
                    u_bowl = d_in / max(float(d_in.max()), 3.0)
                    z_pit = -(float(rng.uniform(1.8, 4.2)) * (0.25 + 0.75 * (u_bowl ** 0.65)) * wedge) + 0.20 * fbm_sub * (0.3 + 0.7 * u_bowl)
                    pz[cell_int] = np.minimum(pz[cell_int], z_pit[cell_int])
                    ppid[cell_int] = -1
                    ppit[cell_int] = True
                    ppit_w[cell_int] = 1.0

            # 3D deep V-trench channels enclosing islands
            prof_in = np.clip(1.0 - (np.clip(edge_dist / max(gw_in, 1.0), 0.0, 1.0) ** 1.3), 0.28, 1.0)
            prof_out = np.clip(1.0 - (np.clip(d_perim / max(2.0 * gw_out, 1.0), 0.0, 1.0) ** 1.3), 0.28, 1.0)
            z_gin = -float(rng.uniform(3.2, 6.8)) * prof_in + 0.14 * fbm_sub * prof_in
            z_gout = -float(rng.uniform(1.5, 3.8)) * prof_out + 0.10 * fbm_sub * prof_out
            pz[is_in_g] = np.minimum(pz[is_in_g], z_gin[is_in_g])
            pz[is_out_g] = np.minimum(pz[is_out_g], z_gout[is_out_g])
            ppid[is_groove] = -1
            phair_w[is_out_g] = 0.65

    # 4. Sunlit SHARP-STEP Chipped Concrete Mortar Bevels + Local Warm-Beige Side Spall Pockets!
    wide_core = main_core | spall_pit
    if wide_core.any():
        dist_w = cv2.distanceTransform((~wide_core).astype(np.uint8), cv2.DIST_L2, 5)
        sun_facing = (sun_azim + math.pi * 0.5) if rng.random() < 0.80 else float(rng.uniform(0.0, 2.0 * np.pi))
        sun_facing += float(rng.uniform(-0.55, 0.55))
        wc_sm = cv2.GaussianBlur(wide_core.astype(np.float32), (0, 0), sigmaX=max(3.0, 7.0 * s_fac))
        wgx = cv2.Sobel(wc_sm, cv2.CV_32F, 1, 0, ksize=3)
        wgy = cv2.Sobel(wc_sm, cv2.CV_32F, 0, 1, ksize=3)
        wgn = np.sqrt(wgx * wgx + wgy * wgy) + 1e-6
        out_align = (-wgx * math.cos(sun_facing) - wgy * math.sin(sun_facing)) / wgn
        # Wider realistic chipped bevel reach (0.45..1.65 mm -> ~8..28 px at 4K) so bright bevels are prominently learned!
        reach_mm = np.clip((0.55 * n_scal + 0.95 * out_align - 0.06) * float(rng.uniform(0.48, 1.55)), 0.0, 1.85)
        reach_px = reach_mm / px_mm

        bevel_cand = (plane_id == 0) & (dist_w > 0.0) & (dist_w <= reach_px) & (reach_px >= max(1.8, 2.4 * s_fac))
        nl_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(bevel_cand.astype(np.uint8), connectivity=8)
        touch_b = dist_w <= max(1.8, 2.4 * s_fac)
        bev_mask = np.zeros((N, N), dtype=bool)
        for i in range(1, nl_b):
            if st_b[i, cv2.CC_STAT_AREA] >= int(max(10, 35 * s_fac * s_fac)):
                comp = lab_b == i
                if (comp & touch_b).any():
                    bev_mask[comp] = True

        plane_id[bev_mask] = -1
        bfrac = np.where(bev_mask, np.clip(1.0 - dist_w / np.maximum(reach_px, 1e-3), 0.0, 1.0), 0.0).astype(np.float32)
        bevel_w[bev_mask] = np.clip(0.68 + 0.32 * bfrac[bev_mask], 0.0, 1.0)
        step_mm = float(rng.uniform(0.16, 0.40))
        slope_mm = float(rng.uniform(0.32, 0.85))
        z_bev = -(step_mm + slope_mm * (bfrac ** 1.15)) + 0.10 * rock_fbm * (0.4 + 0.6 * bfrac)
        z_mm = np.where(bev_mask, np.minimum(z_mm, z_bev), z_mm)

        # 4b. Add 1-2 local semicircular warm-beige / chalky-white chipped mortar pockets right beside main crack (User Spot 3!)
        if pts is not None and n_pts > 12 and rng.random() < 0.65:
            yy_all, xx_all = np.mgrid[0:N, 0:N].astype(np.float32)
            for _ in range(int(rng.integers(1, 3))):
                ci = int(rng.integers(n_pts // 5, (4 * n_pts) // 5))
                tv = pts[min(n_pts - 1, ci + 2)] - pts[max(0, ci - 2)]
                tn = float(np.hypot(tv[0], tv[1])) + 1e-6
                side = 1.0 if rng.random() < 0.5 else -1.0
                nx, ny = -tv[1] / tn * side, tv[0] / tn * side
                rad_mm = float(rng.uniform(1.0, 2.6))
                rad_px = rad_mm / px_mm
                cx = float(pts[ci, 0]) + nx * rad_px * float(rng.uniform(0.45, 0.78))
                cy = float(pts[ci, 1]) + ny * rad_px * float(rng.uniform(0.45, 0.78))
                d_poc = np.hypot(xx_all - cx + 3.0 * s_fac * e_x, yy_all - cy + 3.0 * s_fac * e_y)
                poc = (d_poc <= rad_px) & (plane_id == 0)
                if int(poc.sum()) >= int(45 * s_fac * s_fac) and (poc & (dist_w <= max(2.5, 4.0 * s_fac))).any():
                    plane_id[poc] = -1
                    pfrac = np.clip(1.0 - d_poc / max(rad_px, 1.0), 0.0, 1.0)
                    # Blend warm-beige mortar crater (pit_w) + bright chalky edge (bevel_w)
                    pit_w[poc] = np.clip(0.55 + 0.45 * pfrac[poc], 0.0, 1.0)
                    bevel_w[poc] = np.clip(0.35 + 0.55 * (1.0 - pfrac[poc]), 0.0, 1.0) if rng.random() < 0.65 else np.clip(0.25 * pfrac[poc], 0.0, 1.0)
                    z_poc = -(float(rng.uniform(0.28, 0.95)) * (0.30 + 0.70 * (pfrac ** 0.8))) + 0.12 * rock_fbm
                    z_mm = np.where(poc, np.minimum(z_mm, z_poc), z_mm)

    # 5. Add 1-3 realistic 3D air-void pits on unbroken intact slab (plane_id == 0 -> GT stays 0!)
    if rng.random() < 0.60:
        for _ in range(int(rng.integers(1, 4))):
            rad_px = float(rng.uniform(0.35, 1.25)) / px_mm
            pad = int(max(5, rad_px * 2.0))
            if pad * 2 + 12 < N:
                py, px = int(rng.integers(pad + 6, N - pad - 6)), int(rng.integers(pad + 6, N - pad - 6))
                if (plane_id[py - pad : py + pad + 1, px - pad : px + pad + 1] != 0).any():
                    continue
                yy, xx = np.mgrid[py - pad : py + pad + 1, px - pad : px + pad + 1].astype(np.float32)
                d = np.hypot(xx - px, yy - py)
                z_mm[py - pad : py + pad + 1, px - pad : px + pad + 1] -= float(rng.uniform(0.5, 1.5)) * np.clip(1.0 - (d / max(rad_px, 1.0)) ** 2, 0.0, 1.0)

    return z_mm, plane_id, bevel_w, pit_w, hair_w, crumb_locs


def build_blender_mesh(
    name: str,
    N: int,
    slab_m: float,
    z_mm: np.ndarray,
    plane_id: np.ndarray,
    bevel_w: np.ndarray,
    pit_w: np.ndarray,
    hair_w: np.ndarray,
    mat_top,
    mat_frac,
):
    """Build 512x512 3D concrete mesh via vectorized foreach_set (~0.15s) with exact plane-ID materials."""
    # World coordinates in meters: X in [-slab_m/2, +slab_m/2], Y in [+slab_m/2, -slab_m/2] (matching image row order)
    xs = np.linspace(-0.5 * slab_m, 0.5 * slab_m, N, dtype=np.float32)
    ys = np.linspace(0.5 * slab_m, -0.5 * slab_m, N, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = (z_mm * 0.001).astype(np.float32)  # mm -> meters

    coords = np.stack([gx, gy, gz], axis=-1).reshape(-1)
    n_verts = N * N
    Q = (N - 1) * (N - 1)

    r_idx = np.arange(N - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(N - 1, dtype=np.int32)[None, :]
    v00 = (r_idx * N + c_idx).reshape(-1)
    v01 = (r_idx * N + (c_idx + 1)).reshape(-1)
    v11 = ((r_idx + 1) * N + (c_idx + 1)).reshape(-1)
    v10 = ((r_idx + 1) * N + c_idx).reshape(-1)
    # Counter-clockwise winding facing +Z (upward toward camera!)
    loop_verts = np.stack([v00, v10, v11, v01], axis=-1).reshape(-1)

    # EXACT 3D PLANE-ID MATERIAL ASSIGNMENT:
    # A quad is Mat_IntactTopPlane (0 -> GT=0) IFF all 4 corners lie on the SAME intact planar surface (pid >= 0)!
    # Any quad spanning a step cliff, fracture wall, bevel slope, spall pit, or island rim gets Mat_FreshFracture (1 -> GT=1)!
    p00 = plane_id[:-1, :-1]
    p01 = plane_id[:-1, 1:]
    p10 = plane_id[1:, :-1]
    p11 = plane_id[1:, 1:]
    same_intact_plane = (p00 >= 0) & (p00 == p01) & (p00 == p10) & (p00 == p11)
    mat_idx = np.where(same_intact_plane, 0, 1).astype(np.int32).reshape(-1)

    me = bpy.data.meshes.new(name)
    me.vertices.add(n_verts)
    me.vertices.foreach_set("co", coords)

    me.loops.add(4 * Q)
    me.loops.foreach_set("vertex_index", loop_verts)

    me.polygons.add(Q)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * Q, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(Q, 4, dtype=np.int32))
    me.polygons.foreach_set("material_index", mat_idx)
    # Crisp faceted rock normals on wide fracture cliffs/spalls; smooth normals on intact top planes & thin hairlines (zero sawtooth!)
    h00 = hair_w[:-1, :-1]
    h01 = hair_w[:-1, 1:]
    h10 = hair_w[1:, :-1]
    h11 = hair_w[1:, 1:]
    is_hair_quad = (np.maximum(np.maximum(h00, h01), np.maximum(h10, h11)) > 0.4).reshape(-1)
    me.polygons.foreach_set("use_smooth", ((mat_idx == 0) | is_hair_quad).astype(bool))

    # UV map matching vertex grid [0..1]
    uv_layer = me.uv_layers.new(name="UVMap")
    u_v = np.linspace(0.0, 1.0, N, dtype=np.float32)
    v_v = np.linspace(1.0, 0.0, N, dtype=np.float32)
    ug, vg = np.meshgrid(u_v, v_v)
    uv_all = np.stack([ug, vg], axis=-1).reshape(-1, 2)
    loop_uvs = uv_all[loop_verts].reshape(-1)
    uv_layer.data.foreach_set("uv", loop_uvs)

    # Vertex attributes driving Principled BSDF material blends
    for attr_name, arr in [("bevel_w", bevel_w), ("pit_w", pit_w), ("hair_w", hair_w)]:
        att = me.attributes.new(name=attr_name, type="FLOAT", domain="POINT")
        att.data.foreach_set("value", arr.reshape(-1).astype(np.float32))

    me.materials.append(mat_top)
    me.materials.append(mat_frac)
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def add_3d_crumbs_and_fibers(slab_m: float, N: int, crumb_locs, mat_frac, mat_pebble, mat_fiber, rng: np.random.Generator):
    """Add real 3D loose crumbs + protruding wedged aggregate pebbles (GT=1) and hovering 3D white hairs (GT=0)."""
    crumb_objs = []
    for idx, loc in enumerate(crumb_locs):
        cx_px, cy_px, cz_mm = loc[0], loc[1], loc[2]
        is_pebble = bool(loc[3]) if len(loc) > 3 else False
        x = (cx_px / float(N - 1) - 0.5) * slab_m
        y = (0.5 - cy_px / float(N - 1)) * slab_m
        z = (cz_mm + (0.05 if is_pebble else 0.35)) * 0.001
        rad = float(rng.uniform(0.00075, 0.00175)) if is_pebble else float(rng.uniform(0.00020, 0.00058))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3 if is_pebble else 2, radius=rad, location=(x, y, z))
        cobj = bpy.context.active_object
        cobj.name = f"Pebble_{idx}" if is_pebble else f"Crumb_{idx}"
        cobj.scale = (float(rng.uniform(0.75, 1.45)), float(rng.uniform(0.75, 1.45)), float(rng.uniform(0.45, 0.85)))
        cobj.rotation_euler = (float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28)))
        if is_pebble:
            cobj.data.polygons.foreach_set("use_smooth", [True] * len(cobj.data.polygons))
        cobj.data.materials.append(mat_pebble if is_pebble else mat_frac)
        crumb_objs.append(cobj)

    fiber_objs = []
    if rng.random() < 0.45:
        for f_idx in range(int(rng.integers(1, 3))):
            cd = bpy.data.curves.new(f"FiberCurve_{f_idx}", type="CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth = float(rng.uniform(0.000035, 0.000070))
            cd.bevel_resolution = 2
            sp = cd.splines.new("POLY")
            x0, y0 = float(rng.uniform(-0.45 * slab_m, 0.45 * slab_m)), float(rng.uniform(-0.45 * slab_m, 0.45 * slab_m))
            ang = float(rng.uniform(0, 2 * np.pi))
            flen = float(rng.uniform(0.35 * slab_m, 0.85 * slab_m))
            x1, y1 = x0 + flen * math.cos(ang), y0 + flen * math.sin(ang)
            xm = 0.5 * (x0 + x1) + float(rng.normal(0, 0.08 * slab_m))
            ym = 0.5 * (y0 + y1) + float(rng.normal(0, 0.08 * slab_m))
            z_h = float(rng.uniform(0.00012, 0.00045))
            ts = np.linspace(0.0, 1.0, 18)
            sp.points.add(len(ts) - 1)
            for k, t in enumerate(ts):
                px = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * xm + t ** 2 * x1
                py = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * ym + t ** 2 * y1
                pz = z_h * (0.4 + 0.6 * math.sin(math.pi * t))
                sp.points[k].co = (px, py, pz, 1.0)
            fobj = bpy.data.objects.new(f"Fiber_{f_idx}", cd)
            bpy.context.collection.objects.link(fobj)
            fobj.data.materials.append(mat_fiber)
            fiber_objs.append(fobj)

    return crumb_objs, fiber_objs


def add_3d_grass_card(slab_m: float, mat_grass, rng: np.random.Generator):
    """Place a 3D alpha-cutout real 12MP dry grass card hovering at a random slab corner (casts real shadows!)."""
    w_c = float(rng.uniform(0.42, 0.68)) * slab_m
    h_c = w_c * 0.48
    corner_x = -0.5 * slab_m + 0.5 * w_c if rng.random() < 0.5 else 0.5 * slab_m - 0.5 * w_c
    corner_y = -0.5 * slab_m + 0.5 * h_c if rng.random() < 0.5 else 0.5 * slab_m - 0.5 * h_c
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(corner_x, corner_y, 0.0006))
    gobj = bpy.context.active_object
    gobj.name = "GrassCornerCard"
    gobj.scale = (w_c, h_c, 1.0)
    if corner_x > 0:
        gobj.scale.x *= -1.0
    if corner_y > 0:
        gobj.scale.y *= -1.0
    gobj.data.materials.append(mat_grass)
    return gobj


def setup_camera(scene, slab_m: float, rng: np.random.Generator, pan_xy=(0.0, 0.0), fov_frac: float = 0.60, roll_rad: float = 0.0):
    cam_data = bpy.data.cameras.new("InspectCam")
    cam_data.lens = float(rng.uniform(42.0, 62.0))
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.001
    cam_data.clip_end = 10.0

    # Frame inner fov_frac of the 3D slab (+ safe pan) so tilted/rotated camera NEVER sees outer slab border!
    fov_w = fov_frac * slab_m
    dist = fov_w * (cam_data.lens / cam_data.sensor_width)
    tilt = float(rng.uniform(math.radians(1.5), math.radians(6.5)))
    azim = float(rng.uniform(0.0, 2.0 * np.pi))

    cam_obj = bpy.data.objects.new("InspectCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    tx, ty = pan_xy[0] * slab_m, pan_xy[1] * slab_m
    cam_obj.location = (tx + dist * math.sin(tilt) * math.cos(azim), ty + dist * math.sin(tilt) * math.sin(azim), dist * math.cos(tilt))

    from mathutils import Vector
    direction = Vector((tx, ty, 0.0)) - cam_obj.location
    rot_q = direction.to_track_quat("-Z", "Y")
    eul = rot_q.to_euler()
    eul.rotate_axis("Z", roll_rad)
    cam_obj.rotation_euler = eul
    scene.camera = cam_obj
    return cam_obj


def clear_dynamic_objects(keep_names):
    for obj in list(bpy.data.objects):
        if obj.name not in keep_names:
            bpy.data.objects.remove(obj, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for cu in list(bpy.data.curves):
        if cu.users == 0:
            bpy.data.curves.remove(cu)


def draw_red_blue(rgb: np.ndarray, mask: np.ndarray):
    vis = rgb.copy()
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    no, ni = 0, 0
    if hier is not None:
        for idx, cnt in enumerate(cnts):
            if len(cnt) < 3:
                continue
            if hier[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), 2)
                no += 1
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), 2)
                ni += 1
    return vis, no, ni


def main():
    args = parse_blender_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.preview:
        os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, "masks"), exist_ok=True)

    # Clear default Blender scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles_optix(scene, res=args.res, spp=args.spp)
    world, sky_n, bg_n, hsv_w = build_world_nishita(scene)
    mats = build_pbr_materials()

    # Load real uncompressed 12MP concrete slab texture pool
    slab_files = sorted([os.path.join(args.tex_dir, f) for f in os.listdir(args.tex_dir) if f.startswith("slab_") and f.endswith(".png")])
    grass_file = os.path.join(args.tex_dir, "grass_card_rgba.png")
    if not slab_files:
        raise FileNotFoundError(f"No slab_*.png textures found in {args.tex_dir}")
    loaded_slabs = [bpy.data.images.load(p) for p in slab_files]
    grass_img = bpy.data.images.load(grass_file) if os.path.exists(grass_file) else None
    if grass_img is not None:
        mats["img_grass"].image = grass_img
        mats["img_grass_gt0"].image = grass_img

    rng = np.random.default_rng(args.seed)
    N = 512

    import shutil

    vps = 1 if args.preview else max(1, int(args.views_per_slab))
    if args.preview:
        slab_modes = ["spall_heavy", "mixed", "hairline_only", "hairline_branch", "spall_heavy", "pure_negative"][: args.num_samples]
    else:
        n_slabs = math.ceil(args.num_samples / vps)
        slab_modes = (
            ["spall_heavy"] * int(round(0.34 * n_slabs))
            + ["mixed"] * int(round(0.30 * n_slabs))
            + ["hairline_branch"] * int(round(0.18 * n_slabs))
            + ["hairline_only"] * int(round(0.08 * n_slabs))
            + ["pure_negative"] * (n_slabs - int(round(0.34 * n_slabs)) - int(round(0.30 * n_slabs)) - int(round(0.18 * n_slabs)) - int(round(0.08 * n_slabs)))
        )
        rng.shuffle(slab_modes)

    if args.drive_dir and not args.preview:
        os.makedirs(os.path.join(args.drive_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.drive_dir, "masks"), exist_ok=True)

    tmp_rgb = "/content/_cycles_tmp_rgb.png"
    tmp_gt = "/content/_cycles_tmp_gt.png"
    t_all = time.time()
    rendered_now = 0
    sample_idx = 0

    for slab_i, mode in enumerate(slab_modes):
        # Compute sample indices belonging to this 3D slab
        view_indices = []
        for v in range(vps):
            if sample_idx + v < args.num_samples:
                view_indices.append(sample_idx + v)
        sample_idx += len(view_indices)
        if not view_indices:
            break

        # Skip entire 3D slab if --resume and all views already exist locally or on Drive
        if args.resume and not args.preview:
            all_done = True
            for si in view_indices:
                lp_i = os.path.join(args.out_dir, "images", f"{si:04d}.png")
                lp_m = os.path.join(args.out_dir, "masks", f"{si:04d}.png")
                if not (os.path.exists(lp_i) and os.path.exists(lp_m)):
                    if args.drive_dir:
                        dp_i = os.path.join(args.drive_dir, "images", f"{si:04d}.png")
                        dp_m = os.path.join(args.drive_dir, "masks", f"{si:04d}.png")
                        if os.path.exists(dp_i) and os.path.exists(dp_m):
                            shutil.copyfile(dp_i, lp_i)
                            shutil.copyfile(dp_m, lp_m)
                            continue
                    all_done = False
                    break
            if all_done:
                continue

        clear_dynamic_objects(keep_names=set())

        # Physical scale matching 4032x3024 native (0.80..1.05) & 0.5x context (0.50..0.80)
        scale = float(rng.uniform(0.80, 1.05)) if (args.preview or rng.random() < 0.58) else float(rng.uniform(0.50, 0.80))
        vis_mm = args.res * (0.05 / scale)
        slab_mm = vis_mm / 0.56
        slab_m = slab_mm * 0.001

        base_azim = float(rng.uniform(0.0, 2.0 * np.pi))
        z_mm, plane_id, bevel_w, pit_w, hair_w, crumb_locs = build_3d_slab_field(N, slab_mm, base_azim, mode, rng)
        slab_obj = build_blender_mesh("ConcreteSlab", N, slab_m, z_mm, plane_id, bevel_w, pit_w, hair_w, mats["top"], mats["frac"])
        crumb_objs, fiber_objs = add_3d_crumbs_and_fibers(slab_m, N, crumb_locs, mats["frac"], mats["pebble"], mats["fiber"], rng)

        grass_obj = None
        if grass_img is not None and rng.random() < (0.50 if mode == "pure_negative" else 0.22):
            grass_obj = add_3d_grass_card(slab_m, mats["grass"], rng)

        # Keep original beauty materials so multi-view Pass 1 & Pass 2 can cleanly swap back!
        orig_crumb_mats = [c.data.materials[0] for c in crumb_objs]

        for v_k, si in enumerate(view_indices):
            t0 = time.time()
            # Remove previous camera if switching to view 2..vps on the same 3D slab
            if scene.camera is not None:
                old_cam = scene.camera
                scene.camera = None
                bpy.data.objects.remove(old_cam, do_unlink=True)

            # Distinct lighting, sun angle, pebble hue, texture tint, camera pan & roll per view!
            elev = float(rng.uniform(math.radians(28.0), math.radians(62.0)))
            azim = base_azim if v_k == 0 else (base_azim + float(rng.uniform(0.6, 2.6))) % (2.0 * np.pi)
            sky_n.sun_elevation = elev
            sky_n.sun_rotation = azim
            sky_n.sun_size = math.radians(float(rng.uniform(1.0, 14.0)))
            sky_n.sun_intensity = float(rng.uniform(0.80, 1.25))
            sky_n.air_density = float(rng.uniform(0.75, 1.25))
            sky_n.dust_density = float(rng.uniform(0.35, 0.90))
            hsv_w.inputs["Saturation"].default_value = float(rng.uniform(0.18, 0.42))
            bg_n.inputs["Strength"].default_value = float(rng.uniform(0.014, 0.020)) / max(math.sin(elev), 0.45)

            slab_tex = loaded_slabs[int(rng.integers(0, len(loaded_slabs)))]
            mats["img_top"].image = slab_tex
            mats["img_frac"].image = slab_tex
            v_jit = float(rng.uniform(0.88, 1.12))
            s_jit = float(rng.uniform(0.90, 1.12))
            mats["hsv_top"].inputs["Value"].default_value = v_jit
            mats["hsv_top"].inputs["Saturation"].default_value = s_jit
            mats["hsv_frac"].inputs["Value"].default_value = v_jit
            mats["hsv_frac"].inputs["Saturation"].default_value = s_jit
            # Randomize exposed stone pebble tint (brownish-tan / warm grey / buff rock)
            mats["bsdf_pebble"].inputs["Base Color"].default_value = (
                float(rng.uniform(0.38, 0.62)),
                float(rng.uniform(0.35, 0.56)),
                float(rng.uniform(0.30, 0.48)),
                1.0,
            )

            # Restore beauty materials
            slab_obj.data.materials[0] = mats["top"]
            slab_obj.data.materials[1] = mats["frac"]
            for cobj, cm in zip(crumb_objs, orig_crumb_mats):
                cobj.data.materials[0] = cm
            for fobj in fiber_objs:
                fobj.hide_render = False
            if grass_obj is not None:
                grass_obj.data.materials[0] = mats["grass"]

            fov_f = float(rng.uniform(0.48, 0.60))
            max_pan = max(0.0, 0.5 * (0.86 - fov_f * 1.42))
            pan_xy = (0.0, 0.0) if v_k == 0 else (float(rng.uniform(-max_pan, max_pan)), float(rng.uniform(-max_pan, max_pan)))
            roll_rad = 0.0 if v_k == 0 else float(rng.uniform(0.0, 2.0 * np.pi))
            setup_camera(scene, slab_m, rng, pan_xy=pan_xy, fov_frac=fov_f, roll_rad=roll_rad)

            # ---- PASS 1: REAL CYCLES OPTIX MULTI-BOUNCE PBR BEAUTY RGB ----
            scene.cycles.samples = args.spp
            scene.cycles.max_bounces = 4
            scene.cycles.diffuse_bounces = 3
            scene.cycles.use_denoising = True
            scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
            scene.cycles.filter_width = 1.25
            scene.view_settings.view_transform = "AgX"
            scene.render.filepath = tmp_rgb
            bpy.ops.render.render(write_still=True)

            # ---- PASS 2: EXACT 3D PLANE-ID GT MASK (SAME CAMERA & Z-BUFFER, 1-SPP RAW, ZERO AA!) ----
            slab_obj.data.materials[0] = mats["gt0"]
            slab_obj.data.materials[1] = mats["gt1"]
            for cobj in crumb_objs:
                cobj.data.materials[0] = mats["gt1"]
            for fobj in fiber_objs:
                fobj.hide_render = True
            if grass_obj is not None:
                grass_obj.data.materials[0] = mats["grass_gt0"]
            bg_n.inputs["Strength"].default_value = 0.0

            scene.cycles.samples = 1
            scene.cycles.max_bounces = 0
            scene.cycles.diffuse_bounces = 0
            scene.cycles.use_denoising = False
            scene.cycles.filter_width = 0.01
            scene.view_settings.view_transform = "Raw"
            scene.render.filepath = tmp_gt
            bpy.ops.render.render(write_still=True)

            rgb = cv2.cvtColor(cv2.imread(tmp_rgb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            gt_raw = cv2.imread(tmp_gt, cv2.IMREAD_GRAYSCALE)
            msk = (gt_raw > 127).astype(np.uint8) * 255

            nl, lab, st, _ = cv2.connectedComponentsWithStats(msk, connectivity=8)
            msk_clean = np.zeros_like(msk)
            for ci in range(1, nl):
                if st[ci, cv2.CC_STAT_AREA] >= 12:
                    msk_clean[lab == ci] = 255
            cnts, hier = cv2.findContours(msk_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hier is not None:
                for ci, cnt in enumerate(cnts):
                    if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < 28:
                        cv2.drawContours(msk_clean, [cnt], -1, 255, thickness=-1)

            dt = time.time() - t0
            rendered_now += 1
            if args.preview:
                vis, no, ni = draw_red_blue(rgb, msk_clean)
                pair = np.hstack([rgb, np.full((args.res, 6, 3), (255, 255, 0), dtype=np.uint8), vis])
                cv2.imwrite(os.path.join(args.out_dir, f"cycles_{si}_{mode}.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
                print(f"[{si+1}/{args.num_samples}] mode={mode:15s} | {dt:.2f}s | meanRGB={rgb.mean():.1f} | Red:{no} Blue:{ni} | Crack:{100.0*(msk_clean>127).mean():.2f}%")
            else:
                lp_i = os.path.join(args.out_dir, "images", f"{si:04d}.png")
                lp_m = os.path.join(args.out_dir, "masks", f"{si:04d}.png")
                cv2.imwrite(lp_i, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(lp_m, msk_clean)
                if args.drive_dir:
                    shutil.copyfile(lp_i, os.path.join(args.drive_dir, "images", f"{si:04d}.png"))
                    shutil.copyfile(lp_m, os.path.join(args.drive_dir, "masks", f"{si:04d}.png"))
                if (si + 1) % 50 == 0 or (si + 1) == args.num_samples:
                    rate = (time.time() - t_all) / max(1, rendered_now)
                    print(f"[Cycles 1060] {si+1}/{args.num_samples} | elapsed={time.time()-t_all:.1f}s ({rate:.2f}s/img) | last meanRGB={rgb.mean():.1f}")

    print(f"All {args.num_samples} Blender Cycles OptiX samples ready in {time.time()-t_all:.1f}s!")


if __name__ == "__main__":
    main()
