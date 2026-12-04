import cv2
import numpy as np
import pymupdf


def extract_pdf_to_string(pdf_path: str, dpi: int = 200) -> str:
    """
    Processes a PDF using OpenCV layout & table detection + PyMuPDF text extraction,
    and returns the entire extracted content as a single string.
    """
    scale = dpi / 72.0

    def is_page_split_cv(img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        body = thresh[int(h * 0.1):int(h * 0.9), :]
        center_start, center_end = int(w * 0.40), int(w * 0.60)
        center_strip = body[:, center_start:center_end]

        col_ink = np.sum(center_strip > 0, axis=0)
        empty_cols = np.where(col_ink <= 2)[0]

        if len(empty_cols) >= 15:
            split_x_px = center_start + int(np.median(empty_cols))
            return True, split_x_px

        return False, None

    def detect_tables_cv(img_bgr, region_x_offset=0):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h_img, w_img = gray.shape

        shaded_mask = cv2.inRange(hsv, np.array([0, 12, 30]), np.array([180, 255, 252]))

        adapt = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 60))
        h_lines = cv2.morphologyEx(adapt, cv2.MORPH_OPEN, h_kernel, iterations=1)
        v_lines = cv2.morphologyEx(adapt, cv2.MORPH_OPEN, v_kernel, iterations=1)

        table_mask = cv2.bitwise_or(shaded_mask, cv2.add(h_lines, v_lines))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        table_mask = cv2.morphologyEx(table_mask, cv2.MORPH_CLOSE, close_kernel)

        table_contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected_tables = []

        for tc in table_contours:
            tx, ty, tw, th = cv2.boundingRect(tc)
            if tw < w_img * 0.45 or th < 80:
                continue

            sub_v = v_lines[ty:ty + th, tx:tx + tw]
            col_sums = np.sum(sub_v > 0, axis=0)
            v_positions = [x for x in range(int(tw * 0.15), int(tw * 0.85)) if col_sums[x] > th * 0.25]

            col_dividers = [0]
            if v_positions:
                group = [v_positions[0]]
                for x in v_positions[1:]:
                    if x - group[-1] <= 8:
                        group.append(x)
                    else:
                        col_dividers.append(int(np.mean(group)))
                        group = [x]
                col_dividers.append(int(np.mean(group)))
            col_dividers.append(tw)

            if len(col_dividers) < 3:
                continue

            sub_h = h_lines[ty:ty + th, tx:tx + tw]
            row_sums = np.sum(sub_h > 0, axis=1)
            h_positions = [y for y in range(5, th - 5) if row_sums[y] > tw * 0.40]

            row_dividers = [0]
            if h_positions:
                group = [h_positions[0]]
                for y in h_positions[1:]:
                    if y - group[-1] <= 8:
                        group.append(y)
                    else:
                        row_dividers.append(int(np.mean(group)))
                        group = [y]
                row_dividers.append(int(np.mean(group)))
            row_dividers.append(th)

            grid_rows = []
            for r in range(len(row_dividers) - 1):
                y0, y1 = row_dividers[r], row_dividers[r + 1]
                if y1 - y0 < 15:
                    continue
                row_cells = []
                for c in range(len(col_dividers) - 1):
                    x0, x1 = col_dividers[c], col_dividers[c + 1]
                    row_cells.append((
                        tx + x0 + region_x_offset,
                        ty + y0,
                        x1 - x0,
                        y1 - y0
                    ))
                grid_rows.append(row_cells)

            if len(grid_rows) >= 2:
                table_rect_pdf = pymupdf.Rect(
                    (tx + region_x_offset) / scale,
                    ty / scale,
                    (tx + tw + region_x_offset) / scale,
                    (ty + th) / scale
                )
                detected_tables.append((table_rect_pdf, grid_rows))

        detected_tables.sort(key=lambda t: t[0].y0)
        return detected_tables

    def split_section_into_items(page, row_cells):
        if len(row_cells) == 2:
            lx, ly, lw, lh = row_cells[0]
            rx, ry, rw, rh = row_cells[1]

            left_rect = pymupdf.Rect(lx / scale, ly / scale, (lx + lw) / scale, (ly + lh) / scale) + (2, 2, -2, -2)
            right_rect = pymupdf.Rect(rx / scale, ry / scale, (rx + rw) / scale, (ry + rh) / scale) + (2, 2, -2, -2)

            r_words = page.get_text("words", clip=right_rect)
            l_words = page.get_text("words", clip=left_rect)

            r_words.sort(key=lambda w: (w[1], w[0]))
            r_items = []
            for w in r_words:
                if not r_items or abs(w[1] - r_items[-1]["y"]) > 6:
                    r_items.append({"y": w[1], "words": [w[4]]})
                else:
                    r_items[-1]["words"].append(w[4])

            if len(r_items) >= 2:
                l_words.sort(key=lambda w: (round(w[1] / 5), w[0]))
                sub_rows = []
                for idx, r_item in enumerate(r_items):
                    y_start = r_item["y"] - 4
                    y_end = r_items[idx + 1]["y"] - 4 if idx + 1 < len(r_items) else right_rect.y1
                    matched_left = [w[4] for w in l_words if y_start <= w[1] < y_end]
                    sub_rows.append([" ".join(matched_left), " ".join(r_item["words"])])
                return sub_rows

        row_values = []
        for cx, cy, cw, ch in row_cells:
            cell_rect = pymupdf.Rect(cx / scale, cy / scale, (cx + cw) / scale, (cy + ch) / scale)
            cell_text = " ".join(page.get_text("text", clip=cell_rect + (2, 2, -2, -2)).split())
            row_values.append(cell_text)
        return [row_values]

    def extract_region_content(page, img_region, clip_rect, region_x_offset=0):
        tables = detect_tables_cv(img_region, region_x_offset=region_x_offset)
        table_rects = [t[0] for t in tables]

        words = page.get_text("words", clip=clip_rect)
        non_table_words = []
        for w in words:
            word_center = pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
            if not any(t_rect.contains(word_center) for t_rect in table_rects):
                non_table_words.append(w)

        non_table_words.sort(key=lambda w: (round(w[1] / 5), w[0]))
        items = []

        current_line = []
        last_y = None
        line_start_y = None

        for w in non_table_words:
            y0 = w[1]
            if last_y is None or abs(y0 - last_y) <= 5:
                if line_start_y is None:
                    line_start_y = y0
                current_line.append(w[4])
            else:
                items.append((line_start_y, " ".join(current_line)))
                current_line = [w[4]]
                line_start_y = y0
            last_y = y0

        if current_line:
            items.append((line_start_y, " ".join(current_line)))

        for t_idx, (t_rect, grid_rows) in enumerate(tables):
            table_lines = [f"\n[TABLE {t_idx + 1}]"]
            row_counter = 1
            for row_cells in grid_rows:
                for sub_row in split_section_into_items(page, row_cells):
                    if any(cell.strip() for cell in sub_row):
                        table_lines.append(f"Row {row_counter}: " + " | ".join(sub_row))
                        row_counter += 1
            table_lines.append("[END TABLE]\n")
            items.append((t_rect.y0, "\n".join(table_lines)))

        items.sort(key=lambda item: item[0])
        return [content for _, content in items]

    # Process all pages and collect output into a list of strings
    output_chunks = []

    with pymupdf.open(pdf_path) as doc:
        for i in range(len(doc)):
            page = doc[i]

            pix = page.get_pixmap(dpi=dpi, alpha=False)
            img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            is_split, split_x_px = is_page_split_cv(img_bgr)
            rect = page.rect

            output_chunks.append(f"\n=====PAGE {i + 1} (Split: {is_split})=====")

            if is_split and split_x_px is not None:
                split_x_pdf = split_x_px / scale
                left_rect = pymupdf.Rect(0, 0, split_x_pdf, rect.height)
                right_rect = pymupdf.Rect(split_x_pdf, 0, rect.width, rect.height)

                output_chunks.append("--- LEFT SIDE ---")
                output_chunks.extend(extract_region_content(page, img_bgr[:, :split_x_px], left_rect, region_x_offset=0))

                output_chunks.append("--- RIGHT SIDE ---")
                output_chunks.extend(extract_region_content(page, img_bgr[:, split_x_px:], right_rect, region_x_offset=split_x_px))
            else:
                output_chunks.extend(extract_region_content(page, img_bgr, rect, region_x_offset=0))

    return "\n".join(output_chunks).strip()


# # Example Usage
# full_text = extract_pdf_to_string("/content/sem520.pdf")
# print(full_text)
