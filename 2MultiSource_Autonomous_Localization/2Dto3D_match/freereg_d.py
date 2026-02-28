
import os, sys, math, itertools, json
import numpy as np
import cv2
from PIL import Image
import torch
import open3d as o3d
from torchvision import transforms
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# optional faiss
try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False

from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, DDIMScheduler

# ----------------- CONFIG: 在这里直接修改你想要的参数 -----------------
CONFIG = {
    "IMAGE_PATH": "data/test.jpg",
    "PCD_PATH": "data/test.pcd",
    "FX": 525.0,
    "FY": 525.0,
    "CX": 319.5,
    "CY": 239.5,
    "MODEL_SD": "stable-diffusion/stable-diffusion-v1-5",
    "MODEL_CN": "sd-controlnet-depth",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "T_HAT": 150,
    "PCA_DIM": 128,
    "DDIM_ITERS": 20,
    "AUTOTUNE": True,
    "TRY_TZ": [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
    "TRY_SCALE": [1.0],
    "OUT_PREFIX": "run_inline",
    "USE_FAISS": True,
}
# ----------------- end CONFIG -----------------

if not CONFIG["USE_FAISS"]:
    _HAS_FAISS = False

# constants for PnP
PNP_RANSAC_ITER = 50000
PNP_REPROJ_THRESHOLD = 10.0

# ----------------- helpers (same as之前) -----------------
def load_image_rgb(path, target_size=None):
    img = Image.open(path).convert("RGB")
    if target_size is not None:
        img = img.resize(target_size, Image.BILINEAR)
    return np.array(img)

def load_pointcloud(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".las", ".laz"]:
        try:
            import laspy
        except Exception:
            raise RuntimeError("需要 laspy 来读 .las/.laz 文件: pip install laspy")
        las = laspy.read(path)
        pts = np.vstack([las.x, las.y, las.z]).T.astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        return pts, pcd
    else:
        pcd = o3d.io.read_point_cloud(path)
        if pcd.is_empty():
            raise RuntimeError(f"Open3D 无法读取点云或点云为空: {path}")
        pts = np.asarray(pcd.points).astype(np.float32)
        return pts, pcd

def build_intrinsic(fx, fy, cx, cy):
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float32)

def project_with_extrinsic(pts, K, extrinsic=np.eye(4,dtype=np.float32), width=640, height=480):
    homo = np.concatenate([pts, np.ones((pts.shape[0],1),dtype=np.float32)], axis=1)
    pts_cam = (extrinsic @ homo.T).T[:, :3]
    x,y,z = pts_cam[:,0], pts_cam[:,1], pts_cam[:,2]
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    valid = z > 1e-6
    u = np.zeros_like(z); v = np.zeros_like(z)
    u[valid] = (fx * (x[valid] / z[valid]) + cx)
    v[valid] = (fy * (y[valid] / z[valid]) + cy)
    in_bounds = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    cnt_in = int(np.count_nonzero(in_bounds))
    depth = np.zeros((height, width), dtype=np.float32)
    ui = np.floor(u).astype(np.int64); vi = np.floor(v).astype(np.int64)
    for idx in np.where(in_bounds)[0]:
        ui_, vi_, zi = int(ui[idx]), int(vi[idx]), float(z[idx])
        if depth[vi_, ui_] == 0 or zi < depth[vi_, ui_]:
            depth[vi_, ui_] = zi
    stats = {"num_points": int(pts.shape[0]), "z_min": float(np.min(z)), "z_med": float(np.median(z)),
             "z_max": float(np.max(z)), "num_z_pos": int(np.count_nonzero(z>0)), "num_in_bounds": cnt_in}
    return depth, stats

def densify_depth(depth):
    mask = (depth==0).astype(np.uint8)*255
    if np.all(mask==255):
        return depth
    kernel = np.ones((3,3), np.uint8)
    mask_dil = cv2.dilate(mask, kernel, iterations=2)
    depth_norm = depth.copy()
    mx = np.max(depth_norm)
    if mx > 0:
        d8 = (np.clip(depth_norm/mx,0,1)*255).astype(np.uint8)
    else:
        d8 = depth_norm.astype(np.uint8)
    inpainted = cv2.inpaint(d8, mask_dil, 3, cv2.INPAINT_TELEA)
    if mx > 0:
        out = (inpainted.astype(np.float32)/255.0*mx)
    else:
        out = inpainted.astype(np.float32)
    return out

def apply_axis_transform(pts, perm, sign, scale=1.0):
    pts2 = pts[:, list(perm)].copy()
    pts2 = pts2 * np.array(sign, dtype=np.float32)
    if scale != 1.0:
        pts2 = pts2 * float(scale)
    return pts2

def auto_tune_projection(pts, K, width=640, height=480, try_tz=None, try_scale=None, topk_save=3, debug_prefix="autotune"):
    if try_tz is None: try_tz = CONFIG["TRY_TZ"]
    if try_scale is None: try_scale = CONFIG["TRY_SCALE"]
    perms = list(itertools.permutations([0,1,2], 3))
    signs = list(itertools.product([1,-1], repeat=3))
    results = []
    total = len(perms)*len(signs)*len(try_tz)*len(try_scale)
    print(f"[autotune] total combos: {total}")
    cnt = 0; best_cnt = -1
    for perm in perms:
        for sign in signs:
            for scale in try_scale:
                pts_p = apply_axis_transform(pts, perm, sign, scale=scale)
                for tz in try_tz:
                    cnt += 1
                    extr = np.eye(4, dtype=np.float32); extr[2,3] = tz
                    depth, stats = project_with_extrinsic(pts_p, K, extr, width, height)
                    res = {"perm": perm, "sign": sign, "tz": float(tz), "scale": float(scale), "cnt_in": stats["num_in_bounds"], "stats": stats, "depth": depth}
                    results.append(res)
                    if res["cnt_in"] > best_cnt:
                        best_cnt = res["cnt_in"]
                    if cnt % 200 == 0:
                        print(f"[autotune] tried {cnt}/{total} best_cnt={best_cnt}")
    results_sorted = sorted(results, key=lambda x: x["cnt_in"], reverse=True)
    topN = min(topk_save, len(results_sorted))
    for i in range(topN):
        r = results_sorted[i]
        d = r["depth"]; mx = np.max(d) if np.max(d)>0 else 1.0
        fname = f"{debug_prefix}_best_{i+1}_cnt{r['cnt_in']}_perm{r['perm']}_sign{r['sign']}_tz{r['tz']}_scale{r['scale']}.png"
        cv2.imwrite(fname, (np.clip(d/mx,0,1)*255).astype(np.uint8))
        print(f"[autotune] Saved {fname}")
    return results_sorted

# ----------------- FeatureExtractor -----------------
class FeatureExtractor:
    def __init__(self, model_sd, model_cn, device):
        print("[FE] Loading SD+ControlNet pipeline (may take a while)...")
        self.device = device
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            model_sd, controlnet=ControlNetModel.from_pretrained(model_cn),
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32
        ).to(device)
        try:
            self.scheduler = DDIMScheduler.from_pretrained(model_sd, subfolder="scheduler")
        except Exception:
            self.scheduler = getattr(self.pipe, "scheduler", None)
        self.unet = self.pipe.unet
        self.hooks = {}
        self._handles = []

    def _make_prompt_embeds(self, batch_size=1):
        seq_len = 77
        try:
            if hasattr(self.pipe, "tokenizer") and getattr(self.pipe.tokenizer, "model_max_length", None) is not None:
                seq_len = int(self.pipe.tokenizer.model_max_length)
        except Exception:
            pass
        hidden_size = 768
        try:
            if hasattr(self.pipe, "text_encoder") and getattr(self.pipe.text_encoder.config, "hidden_size", None) is not None:
                hidden_size = int(self.pipe.text_encoder.config.hidden_size)
        except Exception:
            pass
        model_dtype = getattr(self.unet, "dtype", torch.float32)
        return torch.zeros((batch_size, seq_len, hidden_size), device=self.device, dtype=model_dtype)

    def inspect_unet(self):
        for name, m in self.unet.named_modules():
            if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.ConvTranspose2d):
                print(name)

    def register_hooks_by_names(self, layer_name_list):
        self.hooks = {}
        self._handles = []
        for n, m in self.unet.named_modules():
            if n in layer_name_list:
                def make_hook(name):
                    def hook(module, inp, outp):
                        self.hooks[name] = outp.detach().cpu()
                    return hook
                h = m.register_forward_hook(make_hook(n))
                self._handles.append(h)
                print(f"[FE] Hook registered: {n}")
        if len(self._handles) == 0:
            raise RuntimeError("没有注册到任何 UNet 层，请调用 inspect_unet() 检查层名。")

    def clear_hooks(self):
        for h in self._handles:
            try: h.remove()
            except: pass
        self._handles = []; self.hooks = {}

    def _encode_to_latent(self, pil_img):
        img = pil_img.resize((512,512), Image.BILINEAR)
        preprocess = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
        x = preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            x_enc = x.half() if self.device.startswith("cuda") else x
            lat = self.pipe.vae.encode(x_enc).latent_dist.mean
            lat = 0.18215 * lat
        return lat

    def _get_noisy_latent(self, latent, t):
        if self.scheduler is None:
            noise = torch.randn_like(latent).to(self.device)
            return latent + noise
        noise = torch.randn_like(latent).to(self.device)
        noisy = self.scheduler.add_noise(latent, noise, torch.tensor([t], device=self.device))
        return noisy

    def _unet_forward_capture(self, noisy_latent, t, controlnet_cond=None):
        with torch.no_grad():
            batch_size = noisy_latent.shape[0]
            prompt_embeds = self._make_prompt_embeds(batch_size=batch_size)
            if controlnet_cond is not None:
                try:
                    _ = self.pipe.controlnet(sample=noisy_latent, timestep=torch.tensor([t], device=self.device),
                                             encoder_hidden_states=prompt_embeds, controlnet_cond=controlnet_cond, return_dict=True)
                except Exception:
                    pass
            unet_out = self.unet(noisy_latent, torch.tensor([t], device=self.device),
                                 encoder_hidden_states=prompt_embeds, return_dict=True)
            return unet_out

    def extract_image_features(self, pil_img, t_hat):
        latent = self._encode_to_latent(pil_img)
        noisy = self._get_noisy_latent(latent, t_hat)
        _ = self._unet_forward_capture(noisy, t_hat)
        return {k: v.cpu().numpy() for k,v in self.hooks.items()}

    def extract_depth_features(self, depth_map, t_hat):
        mm = np.nanmax(depth_map) if np.nanmax(depth_map)>0 else 1.0
        d8 = (np.clip(depth_map/mm,0,1)*255).astype(np.uint8)
        im3 = np.stack([d8,d8,d8], axis=-1)
        pil = Image.fromarray(im3).convert("RGB").resize((512,512), Image.NEAREST)
        in_ch = getattr(getattr(self.unet, "config", None), "in_channels", None)
        if in_ch is None: in_ch = getattr(self.unet, "in_channels", 4)
        latent = torch.randn((1, in_ch, 64, 64), device=self.device, dtype=getattr(self.unet, "dtype", torch.float32))
        cond_t = transforms.ToTensor()(pil).unsqueeze(0).to(self.device)
        prompt_embeds = self._make_prompt_embeds(batch_size=1)
        try:
            _ = self.pipe.controlnet(sample=latent, timestep=torch.tensor([t_hat], device=self.device),
                                     encoder_hidden_states=prompt_embeds, controlnet_cond=cond_t, return_dict=True)
        except Exception:
            pass
        _ = self._unet_forward_capture(latent, t_hat, controlnet_cond=cond_t)
        return {k: v.cpu().numpy() for k,v in self.hooks.items()}

# ----------------- pooling + matcher + PnP -----------------
def pool_and_concat_feature_maps(feat_dict, upsample_to=(480,640)):
    maps = []
    for k,v in feat_dict.items():
        v = v[0]; c,h,w = v.shape
        vt = torch.from_numpy(v).unsqueeze(0)
        vt_up = torch.nn.functional.interpolate(vt, size=upsample_to, mode="bilinear", align_corners=False)
        maps.append(vt_up.squeeze(0).numpy())
    feats = np.concatenate(maps, axis=0)
    H,W = upsample_to
    feats_flat = feats.transpose(1,2,0).reshape(-1, feats.shape[0])
    return feats_flat, (H,W)

def robust_matcher(feats_img, feats_depth, topk=5, ratio_thresh=0.8):
    def l2norm(x): return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)
    X = l2norm(feats_img.astype(np.float32)); Y = l2norm(feats_depth.astype(np.float32))
    d = X.shape[1]
    if _HAS_FAISS:
        idx_y = faiss.IndexFlatIP(d); idx_y.add(Y)
        sims_xy, idxs_xy = idx_y.search(X, topk)
        idx_x = faiss.IndexFlatIP(d); idx_x.add(X)
        sims_yx, idxs_yx = idx_x.search(Y, topk)
    else:
        nn_y = NearestNeighbors(n_neighbors=min(topk,max(1,Y.shape[0]))).fit(Y)
        dist_xy, idxs_xy = nn_y.kneighbors(X, return_distance=True)
        nn_x = NearestNeighbors(n_neighbors=min(topk,max(1,X.shape[0]))).fit(X)
        dist_yx, idxs_yx = nn_x.kneighbors(Y, return_distance=True)
        sims_xy = -dist_xy; sims_yx = -dist_yx
    matches = []
    for i in range(idxs_xy.shape[0]):
        if idxs_xy.shape[1] > 1:
            if sims_xy[i,0] / (sims_xy[i,1] + 1e-9) < ratio_thresh: continue
        for j in idxs_xy[i]:
            if _HAS_FAISS:
                if i in idxs_yx[j]:
                    matches.append((i,j)); break
            else:
                if i in idxs_yx[j]:
                    matches.append((i,j)); break
    return matches

def pnp_ransac_solve(matches, img_coords, depth_pts, K):
    import cv2
    if len(matches) < 6:
        return None, None
    pts2d = np.array([img_coords[i] for i,_ in matches], dtype=np.float32)
    pts3d = np.array([depth_pts[j] for _,j in matches], dtype=np.float32)
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d, pts2d, K, None, iterationsCount=PNP_RANSAC_ITER,
        reprojectionError=PNP_REPROJ_THRESHOLD, confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success: return None, None
    R, _ = cv2.Rodrigues(rvec); t = tvec.reshape(3)
    return R, t

# ----------------- main logic (直接用 CONFIG) -----------------
def main_inline(config):
    print("cuda是否可用：", torch.cuda.is_available())
    img_np = load_image_rgb(config["IMAGE_PATH"], target_size=(640,480))
    pil = Image.fromarray(img_np)
    pts, pcd = load_pointcloud(config["PCD_PATH"])
    K = build_intrinsic(config["FX"], config["FY"], config["CX"], config["CY"])
    extr = np.eye(4, dtype=np.float32)

    # autotune
    if config["AUTOTUNE"]:
        print("[main] Running autotune to find best axis/scale/tz...")
        res_sorted = auto_tune_projection(pts, K, width=640, height=480,
                                          try_tz=config["TRY_TZ"], try_scale=config["TRY_SCALE"],
                                          topk_save=3, debug_prefix=f"{config['OUT_PREFIX']}_autotune")
        best = res_sorted[0]
        print("[main] autotune best:", best["cnt_in"], best["perm"], best["sign"], best["tz"], best["scale"])
        pts = apply_axis_transform(pts, best["perm"], best["sign"], scale=best["scale"])
        extr = np.eye(4, dtype=np.float32); extr[2,3] = best["tz"]
        with open(f"{config['OUT_PREFIX']}_chosen_transform.json","w") as f: json.dump({"perm":best["perm"],"sign":best["sign"],"tz":best["tz"],"scale":best["scale"]}, f, indent=2)
    else:
        print("[main] AUTOTUNE disabled; using identity extrinsic.")

    depth, stats = project_with_extrinsic(pts, K, extr, width=640, height=480)
    print("[main] proj stats:", stats)
    mx = np.max(depth) if np.max(depth)>0 else 1.0
    cv2.imwrite(f"{config['OUT_PREFIX']}_proj_raw.png", (np.clip(depth/mx,0,1)*255).astype(np.uint8))
    depth = densify_depth(depth)
    mx2 = np.max(depth) if np.max(depth)>0 else 1.0
    cv2.imwrite(f"{config['OUT_PREFIX']}_proj_dense.png", (np.clip(depth/mx2,0,1)*255).astype(np.uint8))
    nz = int(np.count_nonzero(depth>0))
    print(f"[main] depth 非零像素: {nz}/{depth.size} ({nz/depth.size*100:.4f}%)")
    if nz == 0:
        print("[main] ERROR: 无有效 depth 像素。请检查点云/相机内参或启用 AUTOTUNE（并尝试更大 TRY_SCALE）。")
        return

    feat_ext = FeatureExtractor(config["MODEL_SD"], config["MODEL_CN"], config["DEVICE"])
    LAYER_NAMES_TO_HOOK = ["mid_block", "up_blocks.1", "up_blocks.3"]
    try:
        feat_ext.register_hooks_by_names(LAYER_NAMES_TO_HOOK)
    except Exception as e:
        print("[main] 注册 hook 失败，尝试 inspect_unet() 以获得层名：")
        feat_ext.inspect_unet()
        raise

    print("[main] 提取图像特征...")
    feats_img = feat_ext.extract_image_features(pil, t_hat=config["T_HAT"])
    print("[main] 提取深度特征...")
    feats_depth = feat_ext.extract_depth_features(depth, t_hat=config["T_HAT"])

    feats_img_flat, (H,W) = pool_and_concat_feature_maps(feats_img, upsample_to=(480,640))
    feats_depth_flat, _ = pool_and_concat_feature_maps(feats_depth, upsample_to=(480,640))

    valid_mask = (depth.reshape(-1) > 0)
    valid_indices = np.nonzero(valid_mask)[0]
    print(f"[main] 有效 depth 像素数 = {len(valid_indices)} / {depth.size}")
    if len(valid_indices) == 0:
        print("[main] 无有效 depth 像素，脚本退出。")
        return
    feats_depth_valid = feats_depth_flat[valid_indices]

    all_feats = np.vstack([feats_img_flat, feats_depth_valid]).astype(np.float32)
    n_comp = min(config["PCA_DIM"], max(2, all_feats.shape[1]-1))
    print(f"[main] PCA fitting n_comp={n_comp}")
    pca = PCA(n_components=n_comp); pca.fit(all_feats)
    feats_img_p = pca.transform(feats_img_flat.astype(np.float32))
    feats_depth_p_valid = pca.transform(feats_depth_valid.astype(np.float32))

    print("[main] Robust matching ...")
    matches_raw = robust_matcher(feats_img_p, feats_depth_p_valid, topk=5, ratio_thresh=0.8)
    print("[main] raw matches:", len(matches_raw))
    matches = [(i_img, valid_indices[j_depth]) for (i_img,j_depth) in matches_raw]
    print("[main] mapped matches:", len(matches))

    verts = []
    for v in range(H):
        for u in range(W):
            z = depth[v,u]
            if z <= 0:
                verts.append([np.nan, np.nan, np.nan])
            else:
                x = (u - config["CX"]) * z / config["FX"]
                y = (v - config["CY"]) * z / config["FY"]
                verts.append([x,y,z])
    verts = np.array(verts, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    img_coords = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1)

    valid_matches = [(a,b) for (a,b) in matches if not np.isnan(verts[b]).any()]
    print("[main] valid_matches with 3D:", len(valid_matches))
    vis_img = img_np.copy()
    for (i,j) in valid_matches[:1000]:
        x,y = img_coords[i].astype(int)
        cv2.circle(vis_img, (int(x), int(y)), 2, (0,255,0), -1)
    cv2.imwrite(f"{config['OUT_PREFIX']}_matches_vis.png", cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    print(f"[main] saved matches visualization to {config['OUT_PREFIX']}_matches_vis.png")

    R, t = pnp_ransac_solve(valid_matches, img_coords, verts, K)
    if R is None:
        print("[main] Pose estimation failed.")
    else:
        print("[main] Estimated pose R:\n", R)
        print("[main] t:\n", t)
        np.savez(f"{config['OUT_PREFIX']}_pose.npz", R=R, t=t)

    print("[main] Done.")

if __name__ == "__main__":
    main_inline(CONFIG)
