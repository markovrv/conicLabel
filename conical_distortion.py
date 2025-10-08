import numpy as np
import cv2
import math
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

def _gentle_sharpen_nonbg(img: np.ndarray) -> np.ndarray:
    """
    Выполняет мягкое повышение резкости только на не-белых областях,
    чтобы не возникали серые ореолы на белом фоне.
    """
    if img is None or img.size == 0:
        return img
    # Лёгкое повышение резкости через unsharp mask
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=0.8, sigmaY=0.8)
    sharpened = cv2.addWeighted(img, 1.15, blurred, -0.15, 0)
    # Маска не-белых пикселей
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    non_bg = gray < 250
    if not np.any(non_bg):
        return img
    out = img.copy()
    out[non_bg] = sharpened[non_bg]
    return out

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

def imwrite_unicode(path, img):
    # Выбираем кодек по расширению
    ext = '.png'
    if '.' in path:
        ext = '.' + path.split('.')[-1].lower()
    # Параметры кодека для более высокого визуального качества
    params = []
    if ext in ('.jpg', '.jpeg'):
        if hasattr(cv2, 'IMWRITE_JPEG_QUALITY'):
            params += [cv2.IMWRITE_JPEG_QUALITY, 95]
        if hasattr(cv2, 'IMWRITE_JPEG_PROGRESSIVE'):
            params += [cv2.IMWRITE_JPEG_PROGRESSIVE, 1]
        if hasattr(cv2, 'IMWRITE_JPEG_OPTIMIZE'):
            params += [cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    elif ext == '.png':
        # PNG без потерь; уменьшим степень сжатия для уменьшения артефактов фильтрации
        if hasattr(cv2, 'IMWRITE_PNG_COMPRESSION'):
            params += [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext == '.webp':
        if hasattr(cv2, 'IMWRITE_WEBP_QUALITY'):
            params += [cv2.IMWRITE_WEBP_QUALITY, 95]

    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(path)
    return True

def warp_label_for_conical_frustum(label_path, top_diameter_mm, bottom_diameter_mm, output_path=None):
    """
    Преобразует прямоугольную этикетку в сектор кольца (развёртка усечённого конуса),
    чтобы верхний и нижний край стали дугами окружности.

    Args:
        label_path: путь к исходной прямоугольной этикетке (картинка дизайна).
        top_diameter_mm: диаметр банки сверху, мм.
        bottom_diameter_mm: диаметр снизу, мм.
        output_path: файл для сохранения результата.

    Returns:
        Сектор-картинка (numpy BGR), где верх/низ — дуги окружности.
    """
    # Загрузка исходной этикетки
    src = imread_unicode(label_path)
    if src is None:
        raise ValueError("Не удалось загрузить изображение этикетки")

    # Перед преобразованием переворачиваем изображение на 180 градусов
    src = cv2.rotate(src, cv2.ROTATE_180)
    src_h, src_w = src.shape[:2]

    # Радиусы и их порядок не важен — используем внутренний/внешний
    r_top = max(1e-6, 0.5 * float(top_diameter_mm))
    r_bottom = max(1e-6, 0.5 * float(bottom_diameter_mm))
    r_in = min(r_top, r_bottom)
    r_out = max(r_top, r_bottom)
    delta_r = max(1e-6, (r_out - r_in))

    # Ограничим итоговый холст по памяти
    MAX_CANVAS_SIDE = 8000
    pad = 4
    # Выбираем масштаб так, чтобы внешний радиус поместился в холст
    k_max = (MAX_CANVAS_SIDE / 2 - pad) / r_out
    k_max = max(k_max, 1e-3)

    # Толщина кольца в пикселях и новая высота исходника после даунскейла
    ring_thickness_px = max(1, int(round(k_max * delta_r)))
    scale_src = ring_thickness_px / float(max(1, src_h))
    resized_h = max(1, ring_thickness_px)
    resized_w = max(1, int(round(src_w * scale_src)))
    src_resized = cv2.resize(src, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

    # Пересчёт параметров после ресайза
    k = resized_h / delta_r
    R_in = k * r_in
    R_out = k * r_out
    R_mid = 0.5 * (R_in + R_out)
    alpha = resized_w / max(R_mid, 1e-6)

    # Холст
    canvas_radius = int(math.ceil(R_out))
    H = W = min(MAX_CANVAS_SIDE, 2 * canvas_radius + 2 * pad)
    cx = cy = H // 2

    # Карты для обратного преобразования
    map_x = np.full((H, W), -1, dtype=np.float32)
    map_y = np.full((H, W), -1, dtype=np.float32)

    theta0 = -0.5 * alpha

    yy, xx = np.indices((H, W), dtype=np.float32)
    dx = xx - cx
    dy = yy - cy
    R = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Заворачиваем угол в диапазон сектора
    two_pi = 2.0 * math.pi
    ang_shifted = ang - theta0
    ang_mod = np.mod(ang_shifted, two_pi)
    ang_final = ang_mod + theta0

    inside_ring = (R >= R_in) & (R <= R_out)
    inside_angle = (ang_final >= theta0) & (ang_final <= (theta0 + alpha))
    mask = inside_ring & inside_angle

    if np.any(mask):
        v = (R[mask] - R_in) / max((R_out - R_in), 1e-6)
        u = (ang_final[mask] - theta0) / max(alpha, 1e-6)
        # Исправление зеркала: инвертируем горизонтальную координату
        src_x = (1.0 - u) * (resized_w - 1)
        src_y = v * (resized_h - 1)
        map_x[mask] = src_x.astype(np.float32)
        map_y[mask] = src_y.astype(np.float32)

    background = (255, 255, 255)
    warped = cv2.remap(
        src_resized,
        map_x,
        map_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=background
    )

    # Обрезаем лишнее поле: оставляем только область с не-фоновыми пикселями
    crop_x1 = crop_y1 = crop_x2 = crop_y2 = None
    cropped_w = cropped_h = None
    if warped is not None and warped.size > 0:
        # Маска не-белых пикселей
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        non_bg = gray < 250
        if np.any(non_bg):
            ys, xs = np.where(non_bg)
            y1, y2 = int(np.min(ys)), int(np.max(ys))
            x1, x2 = int(np.min(xs)), int(np.max(xs))
            # Добавим небольшой отступ в 1-2px, не выходя за границы
            pad = 1
            y1 = max(0, y1 - pad)
            x1 = max(0, x1 - pad)
            y2 = min(warped.shape[0] - 1, y2 + pad)
            x2 = min(warped.shape[1] - 1, x2 + pad)
            # сохраняем параметры обрезки для генерации SVG
            crop_x1, crop_y1, crop_x2, crop_y2 = x1, y1, x2, y2
            cropped_w = (crop_x2 - crop_x1 + 1)
            cropped_h = (crop_y2 - crop_y1 + 1)
            warped = warped[y1:y2+1, x1:x2+1]

    # Повернуть итог на 270 градусов
    if warped is not None and warped.size > 0:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # Мягкое повышение резкости только по контенту
        warped = _gentle_sharpen_nonbg(warped)

    if output_path:
        imwrite_unicode(output_path, warped)

        # Попутно генерируем SVG-контур для плоттера
        try:
            # Если обрезки не было, примем весь холст как область
            if crop_x1 is None:
                crop_x1 = 0
                crop_y1 = 0
                crop_x2 = W - 1
                crop_y2 = H - 1
                cropped_w = crop_x2 - crop_x1 + 1
                cropped_h = crop_y2 - crop_y1 + 1

            # Строим точки внешней и внутренней дуг до обрезки
            theta_start = theta0
            theta_end = theta0 + alpha
            num_seg = max(64, int(alpha * 180 / math.pi))
            thetas_outer = np.linspace(theta_start, theta_end, num_seg, dtype=np.float64)
            thetas_inner = np.linspace(theta_end, theta_start, num_seg, dtype=np.float64)

            outer_x = cx + R_out * np.cos(thetas_outer)
            outer_y = cy + R_out * np.sin(thetas_outer)
            inner_x = cx + R_in * np.cos(thetas_inner)
            inner_y = cy + R_in * np.sin(thetas_inner)

            # Перенос в систему координат после обрезки
            outer_x -= crop_x1
            outer_y -= crop_y1
            inner_x -= crop_x1
            inner_y -= crop_y1

            # Поворот на 90° против часовой стрелки, как для изображения
            # x' = y, y' = (cropped_w - 1) - x
            outer_x_r = outer_y
            outer_y_r = (cropped_w - 1) - outer_x
            inner_x_r = inner_y
            inner_y_r = (cropped_w - 1) - inner_x

            pts_x = np.concatenate([outer_x_r, inner_x_r])
            pts_y = np.concatenate([outer_y_r, inner_y_r])

            svg_w = int(warped.shape[1])
            svg_h = int(warped.shape[0])

            def fmt(val):
                return f"{float(val):.3f}"

            if pts_x.size > 0:
                d_parts = [f"M {fmt(pts_x[0])} {fmt(pts_y[0])}"]
                for i in range(1, pts_x.size):
                    d_parts.append(f"L {fmt(pts_x[i])} {fmt(pts_y[i])}")
                d_parts.append("Z")
                d_attr = " ".join(d_parts)

                base, ext = output_path.rsplit('.', 1)
                svg_path = base + ".svg"
                svg = (
                    f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{svg_w}\" height=\"{svg_h}\" viewBox=\"0 0 {svg_w} {svg_h}\">"
                    f"<path d=\"{d_attr}\" fill=\"none\" stroke=\"black\" stroke-width=\"1\"/>"
                    f"</svg>"
                )
                with open(svg_path, 'w', encoding='utf-8') as f:
                    f.write(svg)
        except Exception:
            # Генерация SVG — не критична для основного результата
            pass

    return warped

def launch_gui():
    root = tk.Tk()
    root.title("Этикетка для усечённого конуса (банки)")
    root.geometry("900x650")

    state = {
        'image_path': None,
        'preview_imgtk': None,
        'preview_cv': None
    }

    def bgr_to_pil(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def select_image():
        path = filedialog.askopenfilename(title="Выберите изображение",
                                          filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")])
        if path:
            state['image_path'] = path
            lbl_image_path.config(text=path)

    def show_preview(cv_img):
        state['preview_cv'] = cv_img
        pil_img = bgr_to_pil(cv_img)
        # Масштабируем под область предпросмотра, сохраняя пропорции
        max_w, max_h = 600, 420
        w, h = pil_img.size
        scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        pil_disp = pil_img.resize(new_size, Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(pil_disp)
        state['preview_imgtk'] = imgtk
        canvas_preview.config(image=imgtk)

    def run_warp():
        try:
            if not state['image_path']:
                messagebox.showwarning("Внимание", "Сначала выберите изображение")
                return
            top_d = float(entry_top.get())
            bottom_d = float(entry_bottom.get())
            result = warp_label_for_conical_frustum(state['image_path'], top_d, bottom_d, output_path=None)
            show_preview(result)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def save_output():
        try:
            if not state['image_path']:
                messagebox.showwarning("Внимание", "Сначала выберите изображение")
                return
            top_d = float(entry_top.get())
            bottom_d = float(entry_bottom.get())
            out_path = filedialog.asksaveasfilename(defaultextension=".png",
                                                    filetypes=[("PNG", "*.png")],
                                                    title="Сохранить результат")
            if not out_path:
                return
            # Запускаем с output_path — сохранит PNG и SVG рядом
            _ = warp_label_for_conical_frustum(state['image_path'], top_d, bottom_d, output_path=out_path)
            messagebox.showinfo("Готово", "PNG и SVG контур сохранены")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    # Панель ввода
    frame_controls = tk.Frame(root)
    frame_controls.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

    btn_select = tk.Button(frame_controls, text="Выбрать изображение", command=select_image)
    btn_select.grid(row=0, column=0, padx=5, pady=5, sticky="w")

    lbl_image_path = tk.Label(frame_controls, text="Файл не выбран", anchor="w")
    lbl_image_path.grid(row=0, column=1, padx=5, pady=5, sticky="w")

    tk.Label(frame_controls, text="Верхний диаметр, мм:").grid(row=1, column=0, padx=5, pady=5, sticky="e")
    entry_top = tk.Entry(frame_controls, width=10)
    entry_top.grid(row=1, column=1, padx=5, pady=5, sticky="w")

    tk.Label(frame_controls, text="Нижний диаметр, мм:").grid(row=2, column=0, padx=5, pady=5, sticky="e")
    entry_bottom = tk.Entry(frame_controls, width=10)
    entry_bottom.grid(row=2, column=1, padx=5, pady=5, sticky="w")

    btn_run = tk.Button(frame_controls, text="Преобразовать и показать", command=run_warp)
    btn_run.grid(row=3, column=0, padx=5, pady=10, sticky="w")

    btn_save = tk.Button(frame_controls, text="Сохранить PNG + SVG", command=save_output)
    btn_save.grid(row=3, column=1, padx=5, pady=10, sticky="w")

    # Область предпросмотра
    frame_preview = tk.Frame(root, bd=1, relief=tk.SUNKEN)
    frame_preview.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

    canvas_preview = tk.Label(frame_preview, bg="#ddd")
    canvas_preview.pack(fill=tk.BOTH, expand=True)

    root.mainloop()

def main():
    # Запуск GUI по умолчанию
    launch_gui()

if __name__ == "__main__":
    main()