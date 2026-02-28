import argparse
import time
from pathlib import Path
import cv2
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from numpy import random
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, check_requirements, check_imshow, non_max_suppression, apply_classifier, \
    scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
from utils.plots import plot_one_box
from utils.torch_utils import select_device, load_classifier, time_synchronized, TracedModel
import PIL.Image as Image
import PIL.ImageDraw as ImageDraw
import PIL.ImageFont as ImageFont


# ======================== 所有参数全部在这里修改！一行不用动其他代码 ========================
# 拥堵判定核心参数配置
class CongestionConfig:
    # 1. 场景基础参数（原命令行的--scene-area、--floor-type 迁移到这里，直接改数值）
    scene_area = 20  # 场景面积（平方米），按需修改
    floor_type = "ground1-2"  # 楼层类型，可选值：underground2/underground1/ground1-2/ground3/ground4+
    floor_density = {
        "underground2": 0.56,  # 地下第二层
        "underground1": 0.60,  # 地下第一层
        "ground1-2": 0.50,  # 地上第一、二层
        "ground3": 0.45,  # 地上第三层
        "ground4+": 0.35  # 地上第四层及以上
    }
    K = 3  # K-means聚类簇数（近、中、远），无需修改

    # 2. 【核心重点】静态判定阈值（你要扩大的间距阈值在这里！）
    tau_iou = 0.05  # 重叠判定阈值(IOU)，0~1之间，越大越容易判定重叠拥堵
    tau_dist = 85  # 间距达标率阈值（%），小于该值判定拥堵，建议80-90
    dist_threshold_mode = "fixed"  # 间距阈值模式：fixed=固定像素值【推荐】，dynamic=动态倍数
    dist_threshold_fixed = 200  # ✅ 【重中之重】固定像素间距阈值，数值越大=间距阈值越大=判定越宽松
    dist_threshold_times = 4  # 动态模式：簇内平均宽度的倍数，原2倍→改为4倍，数值越大越宽松

    # 3. 动态判定阈值（纯像素计算，无需修改，默认值够用）
    track_iou_thres = 0.25  # 跨帧匹配IOU阈值
    frame_window = 2  # 跟踪时间窗口（秒）
    tau_v = 5  # 静止速度阈值【像素/帧】，<5像素/帧=静止，纯像素计算！
    tau_S = 0.08  # 缩放有效阈值
    tau_theta = 60  # 方向判定阈值（°）
    tau_num = 0.85  # 移动/缩放比例阈值（%）


# ==========================================================================================

# ====================== 新增：解决OpenCV中文乱码的核心函数 ======================
def cv2_add_chinese_text(img, text, position, text_color=(0, 255, 0), text_size=30):
    """
    OpenCV 绘制中文的函数，解决cv2.putText中文乱码问题
    :param img: 原图
    :param text: 要绘制的中文文本
    :param position: 绘制位置 (x,y)
    :param text_color: 字体颜色 BGR格式
    :param text_size: 字体大小
    :return: 绘制好的图像
    """
    # 转OpenCV的BGR格式为PIL的RGB格式
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # 创建绘制对象
    draw = ImageDraw.Draw(img_pil)
    # 设置字体（Windows系统自带的宋体，绝对存在，无需额外下载）
    font = ImageFont.truetype("simhei.ttf", text_size, encoding="utf-8")
    # 绘制文本
    draw.text(position, text, fill=text_color, font=font)
    # 转回OpenCV的BGR格式
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return img
# =============================================================================

# 拥堵判定核心类
class CongestionDetector:
    def __init__(self, config):
        self.config = config
        self.frame_buffer = []  # 帧缓存，存储(frame_idx, dets)
        self.scene_area = None  # 场景面积（m²）
        self.floor_type = None  # 楼层类型
        self.N = None  # 最大容纳人数阈值
        self.fps = None  # 视频帧率

    # 步骤1：初始化场景参数，计算阈值N
    def init_scene_params(self):
        self.scene_area = self.config.scene_area
        self.floor_type = self.config.floor_type
        if self.floor_type not in self.config.floor_density:
            raise ValueError(f"楼层类型错误，可选值：{list(self.config.floor_density.keys())}")
        # 计算最大容纳人数阈值N
        self.N = self.config.floor_density[self.floor_type] * self.scene_area
        print(
            f"场景参数初始化完成 - 场景面积：{self.scene_area}m²，楼层类型：{self.floor_type}，最大容纳人数阈值N：{self.N:.0f}")

    # 步骤3：K-means聚类检测框（基于检测框面积）
    def cluster_detections(self, dets):
        if len(dets) < self.config.K:
            return [dets]  # 检测框数量不足时，不聚类
        # 提取检测框面积作为聚类特征
        areas = np.array([det['area'] for det in dets]).reshape(-1, 1)
        # K-means聚类
        kmeans = KMeans(n_clusters=self.config.K, random_state=42)
        labels = kmeans.fit_predict(areas)
        # 按聚类标签分组
        clusters = []
        for label in range(self.config.K):
            cluster = [dets[i] for i, lbl in enumerate(labels) if lbl == label]
            if cluster:  # 过滤空簇
                clusters.append(cluster)
        return clusters

    # 计算两个检测框的IOU
    def calculate_iou(self, box1, box2):
        # box格式：(x1, y1, x2, y2) 纯像素坐标
        x1_min = max(box1[0], box2[0])
        y1_min = max(box1[1], box2[1])
        x2_max = min(box1[2], box2[2])
        y2_max = min(box1[3], box2[3])
        inter_area = max(0, x2_max - x1_min) * max(0, y2_max - y1_min)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        return inter_area / union_area if union_area > 0 else 0

    # 计算两个检测框的中心间距【纯像素坐标，无转换】
    def calculate_distance(self, center1, center2):
        # 直接返回像素欧式距离，核心修改：纯像素计算！
        return np.sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)

    # 步骤4：计算簇内重叠度Ok和间距达标率Pdist【核心：间距阈值修改在这里】
    def calculate_static_metrics(self, cluster):
        n = len(cluster)
        if n < 2:
            return 0.0, 100.0  # 单个检测框，无重叠，间距达标率100%

        total_pairs = n * (n - 1) // 2
        overlap_pairs = 0
        valid_dist_pairs = 0

        # 计算簇内平均宽度
        avg_width = np.mean([det['w'] for det in cluster])

        # ========== 核心修改：间距阈值二选一，按需开启 ==========
        if self.config.dist_threshold_mode == "fixed":
            dist_threshold = self.config.dist_threshold_fixed  # 固定像素值【推荐】
        else:
            dist_threshold = self.config.dist_threshold_times * avg_width  # 动态倍数
        # ======================================================

        # 遍历所有框对，纯像素计算间距和重叠
        for i in range(n):
            for j in range(i + 1, n):
                det_i = cluster[i]
                det_j = cluster[j]
                # 计算重叠度
                iou = self.calculate_iou(det_i['xyxy'], det_j['xyxy'])
                if iou >= self.config.tau_iou:
                    overlap_pairs += 1
                # 计算间距达标率【纯像素】
                dist = self.calculate_distance(det_i['center'], det_j['center'])
                if dist > dist_threshold:
                    valid_dist_pairs += 1

        Ok = (overlap_pairs / total_pairs) * 100 if total_pairs > 0 else 0.0
        Pdist = (valid_dist_pairs / total_pairs) * 100 if total_pairs > 0 else 100.0
        return Ok, Pdist

    # 步骤5：跨帧检测框跟踪（IOU匹配+匈牙利算法）
    def track_detections(self, prev_dets, curr_dets):
        if not prev_dets or not curr_dets:
            return []
        iou_matrix = np.zeros((len(prev_dets), len(curr_dets)))
        for i, prev_det in enumerate(prev_dets):
            for j, curr_det in enumerate(curr_dets):
                iou_matrix[i, j] = self.calculate_iou(prev_det['xyxy'], curr_det['xyxy'])
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matches = []
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= self.config.track_iou_thres:
                matches.append((prev_dets[r], curr_dets[c]))
        return matches

    # 计算检测框移动速度【纯像素计算：像素/帧，核心修改，移除米转换】
    def calculate_speed(self, prev_center, curr_center):
        # 直接返回 像素距离 ，速度单位：像素/帧，无需时间转换，更贴合帧处理逻辑
        return self.calculate_distance(prev_center, curr_center)

    # 计算位移方向与通道走向的夹角（纯像素坐标）
    def calculate_angle(self, prev_center, curr_center):
        delta_x = curr_center[0] - prev_center[0]
        delta_y = curr_center[1] - prev_center[1]
        if delta_x == 0 and delta_y == 0:
            return 90.0  # 静止，夹角90°
        angle_rad = np.arctan2(abs(delta_y), abs(delta_x))
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    # 计算检测框缩放变化率（纯像素宽高）
    def calculate_scale_rate(self, prev_w, prev_h, curr_w, curr_h):
        w_rate = abs((curr_w - prev_w) / prev_w) if prev_w > 0 else 0.0
        h_rate = abs((curr_h - prev_h) / prev_h) if prev_h > 0 else 0.0
        return w_rate + h_rate

    # 步骤5：计算移动人数比例rvi和正常缩放比例rzoom【纯像素计算】
    def calculate_dynamic_metrics(self):
        if len(self.frame_buffer) < 2:
            return None, None

        all_dets = []
        for frame_idx, dets in self.frame_buffer:
            all_dets.append(dets)

        tracked_dets = []
        for i in range(len(all_dets) - 1):
            prev_dets = all_dets[i]
            curr_dets = all_dets[i + 1]
            matches = self.track_detections(prev_dets, curr_dets)
            tracked_dets.extend(matches)

        if not tracked_dets:
            return 0.0, 0.0

        moving_count = 0
        normal_scale_count = 0
        total_tracked = len(tracked_dets)

        for prev_det, curr_det in tracked_dets:
            # 速度判定【纯像素/帧】
            speed = self.calculate_speed(prev_det['center'], curr_det['center'])
            if speed >= self.config.tau_v:
                moving_count += 1

            # 缩放和方向判定【纯像素】
            scale_rate = self.calculate_scale_rate(prev_det['w'], prev_det['h'], curr_det['w'], curr_det['h'])
            if scale_rate >= self.config.tau_S:
                angle = self.calculate_angle(prev_det['center'], curr_det['center'])
                if angle >= self.config.tau_theta:
                    normal_scale_count += 1

        rvi = (moving_count / total_tracked) * 100 if total_tracked > 0 else 0.0
        rzoom = (normal_scale_count / total_tracked) * 100 if total_tracked > 0 else 0.0
        return rvi, rzoom

    # 核心拥堵判定逻辑
    def judge_congestion(self, dets, frame_idx):
        if self.N is None:
            raise ValueError("请先调用init_scene_params初始化场景参数")

        Nt = len(dets)
        print(f"第{frame_idx}帧 - 检测框数量：{Nt}，阈值N：{self.N:.0f}")

        # 更新帧缓存
        self.frame_buffer.append((frame_idx, dets))
        max_frames = int(self.config.frame_window * self.fps)
        if len(self.frame_buffer) > max_frames:
            self.frame_buffer.pop(0)

        # 步骤2：数量未超阈值，动态判定
        if Nt <= self.N:
            print(f"第{frame_idx}帧 - 检测框数量未超过阈值，进行动态判定")
            rvi, rzoom = self.calculate_dynamic_metrics()
            if rvi is None or rzoom is None:
                print(f"第{frame_idx}帧 - 帧缓存不足，动态判定初始化中")
                return "初始化中", 0.0
            print(f"第{frame_idx}帧 - 动态指标：移动人数比例{rvi:.1f}%，正常缩放比例{rzoom:.1f}%")
            if rvi >= self.config.tau_num * 100 and rzoom >= self.config.tau_num * 100:
                return "不拥堵", 100.0
            else:
                return "轻度拥堵", 60.0

        # 步骤3：K-means聚类
        clusters = self.cluster_detections(dets)
        print(f"第{frame_idx}帧 - 聚类完成，得到{len(clusters)}个簇")

        # 步骤4：静态判定
        is_congested = False
        for idx, cluster in enumerate(clusters):
            Ok, Pdist = self.calculate_static_metrics(cluster)
            print(f"第{frame_idx}帧 - 簇{idx + 1}：重叠度{Ok:.1f}%，间距达标率{Pdist:.1f}%")
            if Ok > self.config.tau_iou * 100 and Pdist < self.config.tau_dist:
                is_congested = True
                break

        if is_congested:
            print(f"第{frame_idx}帧 - 静态判定为重度拥堵")
            return "重度拥堵", 30.0

        # 步骤5：动态判定
        print(f"第{frame_idx}帧 - 静态指标未达标，进行动态判定")
        rvi, rzoom = self.calculate_dynamic_metrics()
        if rvi is None or rzoom is None:
            return "初始化中", 0.0
        print(f"第{frame_idx}帧 - 动态指标：移动人数比例{rvi:.1f}%，正常缩放比例{rzoom:.1f}%")
        if rvi >= self.config.tau_num * 100 and rzoom >= self.config.tau_num * 100:
            return "不拥堵", 90.0
        elif rvi >= self.config.tau_num * 70 or rzoom >= self.config.tau_num * 70:
            return "轻度拥堵", 50.0
        else:
            return "重度拥堵", 20.0


# 主检测函数
def detect(congestion_detector):
    source, weights, view_img, save_txt, imgsz, trace = opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size, not opt.no_trace
    save_img = True  # 强制保存结果，解决Windows cv2.imshow错误
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))

    # 保存目录
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)

    # 禁用Windows实时显示
    if view_img:
        print("⚠️ Windows环境不支持cv2.imshow，已自动禁用实时显示，结果将保存为视频文件（路径：{}）".format(save_dir))
        view_img = False

    # 初始化模型
    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)
    if trace:
        model = TracedModel(model, device, opt.img_size)
    if half:
        model.half()

    # 分类器（默认关闭）
    classify = False
    if classify:
        modelc = load_classifier(name='resnet101', n=2)
        modelc.load_state_dict(torch.load('weights/resnet101.pt', map_location=device)['model']).to(device).eval()

    # 加载数据集
    vid_path, vid_writer = None, None
    if webcam:
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)

    # 类别和颜色
    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

    # 预热模型
    if device.type != 'cpu':
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
    old_img_w = old_img_h = imgsz
    old_img_b = 1
    t0 = time.time()

    # 初始化帧率
    if not webcam and hasattr(dataset, 'vid_cap') and dataset.vid_cap is not None:
        congestion_detector.fps = dataset.vid_cap.get(cv2.CAP_PROP_FPS)
    else:
        congestion_detector.fps = 30
    print(f"视频帧率：{congestion_detector.fps:.1f}fps")

    # 逐帧检测
    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # 模型预热
        if device.type != 'cpu' and (
                old_img_b != img.shape[0] or old_img_h != img.shape[2] or old_img_w != img.shape[3]):
            old_img_b = img.shape[0]
            old_img_h = img.shape[2]
            old_img_w = img.shape[3]
            for i in range(3):
                model(img, augment=opt.augment)[0]

        # 推理
        t1 = time_synchronized()
        with torch.no_grad():
            pred = model(img, augment=opt.augment)[0]
        t2 = time_synchronized()

        # NMS非极大值抑制
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes, agnostic=opt.agnostic_nms)
        t3 = time_synchronized()

        # 分类器（可选）
        if classify:
            pred = apply_classifier(pred, modelc, img, im0s)

        # 处理检测结果
        for i, det in enumerate(pred):
            if webcam:
                p, s, im0, frame = path[i], '%g: ' % i, im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            p = Path(p)
            save_path = str(save_dir / p.name)
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]

            current_dets = []
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "

                # 提取检测框信息【纯像素坐标】
                for *xyxy, conf, cls in reversed(det):
                    xyxy = [int(x.item()) for x in xyxy]
                    x1, y1, x2, y2 = xyxy
                    w = x2 - x1
                    h = y2 - y1
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    area = w * h
                    current_dets.append({
                        'xyxy': xyxy, 'w': w, 'h': h, 'center': center, 'area': area,
                        'conf': conf.item(), 'cls': int(cls.item())
                    })

                    if save_txt:
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                        line = (cls, *xywh, conf) if opt.save_conf else (cls, *xywh)
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img:
                        label = f'{names[int(cls)]} {conf:.2f}'
                        plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=1)

            # 拥堵判定+绘制结果
            if congestion_detector.N is not None:
                congestion_level, capacity = congestion_detector.judge_congestion(current_dets, frame)
                # 设置不同拥堵等级的颜色
                if congestion_level == "初始化中":
                    text_color = (255, 255, 0)  # 黄色
                elif "不拥堵" in congestion_level:
                    text_color = (0, 255, 0)  # 绿色
                elif "轻度拥堵" in congestion_level:
                    text_color = (0, 165, 255)  # 橙色
                else:
                    text_color = (0, 0, 255)  # 红色
                # 用新增的中文绘制函数绘制拥堵等级（解决乱码）
                im0 = cv2_add_chinese_text(im0, f'Congestion: {congestion_level}', (10, 30), text_color, 30)
                # Capacity是英文+数字，用原函数绘制即可
                cv2.putText(im0, f'Capacity: {capacity:.0f}%', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 保存结果
        if save_img:
            if dataset.mode == 'image':
                cv2.imwrite(save_path, im0)
            else:
                if vid_path != save_path:
                    vid_path = save_path
                    if isinstance(vid_writer, cv2.VideoWriter):
                        vid_writer.release()
                    if vid_cap:
                        fps = vid_cap.get(cv2.CAP_PROP_FPS)
                        w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    else:
                        fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path += '.mp4'
                    vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                vid_writer.write(im0)

    # 释放资源
    if isinstance(vid_writer, cv2.VideoWriter):
        vid_writer.release()
        print(f"✅ 视频结果保存至：{save_path}")
    print(f'Done. 总耗时：({time.time() - t0:.3f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='runs/train/smoke/best.pt', help='model.pt path(s)')
    parser.add_argument('--source', type=str, default='inference/1.mp4', help='source')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results (Windows不支持)')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--no-trace', action='store_true', help='don`t trace model')
    # ========== 已删除所有拥堵相关的命令行参数，无需传参 ==========
    opt = parser.parse_args()
    print(opt)

    # 初始化拥堵检测器
    config = CongestionConfig()
    congestion_detector = CongestionDetector(config)
    congestion_detector.init_scene_params()  # 无需传参，直接从配置类读取

    with torch.no_grad():
        if opt.update:
            for opt.weights in ['yolov7.pt']:
                detect(congestion_detector)
                strip_optimizer(opt.weights)
        else:
            detect(congestion_detector)