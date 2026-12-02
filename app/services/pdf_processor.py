import cv2
import pymupdf
import numpy as np
import pytesseract

# Uncomment and set path if Tesseract is not in your system PATH (Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

def detect_red_boxes(pdf_path, dpi=200, min_area=20000) -> list:
    """
    Detects red bounding boxes on every page of a PDF using OpenCV.
    Returns a list of dicts: [{"page": 1, "boxes": [(x, y, w, h), ...]}, ...]
    """
    doc = pymupdf.open(pdf_path)
    boxes_per_page = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.h, pix.w, pix.n
        )

        # Convert to BGR for OpenCV
        img_bgr = cv2.cvtColor(
            img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR
        )
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Red wraps around 0 and 180 in OpenCV HSV space
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 70, 50])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        # Close small gaps in borders so outer box forms a single contour
        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

        # Find outer contours only
        contours, _ = cv2.findContours(
            red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        page_boxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                page_boxes.append((x, y, w, h))

        # Sort boxes left-to-right (by column), then top-to-bottom
        page_boxes.sort(key=lambda b: (b[0] // 50, b[1]))

        boxes_per_page.append({"page": page_num + 1, "boxes": page_boxes})

    return boxes_per_page


def _extract_tables_from_roi(roi, min_cell_area=800):
    """
    Detects grid tables inside an OpenCV ROI using morphological line detection.
    Returns (tables_list, mask_without_tables) where each table is a 2D list of rows & columns.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Invert so lines and text are white on black
    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )

    h_img, w_img = inv.shape
    # Dynamic kernel sizes based on ROI dimensions to isolate straight lines
    hor_len = max(25, w_img // 15)
    ver_len = max(25, h_img // 15)

    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hor_len, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ver_len))

    hor_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hor_kernel, iterations=2)
    ver_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, ver_kernel, iterations=2)

    # Combine horizontal and vertical lines to form the table grid
    grid = cv2.add(hor_lines, ver_lines)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)

    # Find outer table boundaries
    table_contours, _ = cv2.findContours(
        grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    tables = []
    roi_no_tables = roi.copy()

    # Sort tables top-to-bottom
    table_contours = sorted(
        table_contours, key=lambda c: cv2.boundingRect(c)[1]
    )

    for t_cnt in table_contours:
        tx, ty, tw, th = cv2.boundingRect(t_cnt)
        # Skip noise or tiny boxes that aren't real tables
        if tw < 80 or th < 40:
            continue

        table_grid = grid[ty : ty + th, tx : tx + tw]
        # Find individual cells inside this table grid
        cell_contours, _ = cv2.findContours(
            table_grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        cells = []
        for c_cnt in cell_contours:
            cx, cy, cw, ch = cv2.boundingRect(c_cnt)
            # Filter out the outer table contour itself and tiny artifacts
            if (
                cw * ch >= min_cell_area
                and cw < tw * 0.95
                and ch < th * 0.95
            ):
                cells.append((tx + cx, ty + cy, cw, ch))

        # Need at least 2 cells to qualify as a table
        if len(cells) < 2:
            continue

        # Sort cells top-to-bottom, then group into rows based on Y-coordinate proximity
        cells.sort(key=lambda b: (b[1], b[0]))
        rows = []
        current_row = [cells[0]]
        row_y_tolerance = 15

        for cell in cells[1:]:
            if abs(cell[1] - current_row[-1][1]) <= row_y_tolerance:
                current_row.append(cell)
            else:
                # Sort cells in the completed row left-to-right
                current_row.sort(key=lambda b: b[0])
                rows.append(current_row)
                current_row = [cell]

        current_row.sort(key=lambda b: b[0])
        rows.append(current_row)

        # OCR each cell sequentially
        table_data = []
        for row in rows:
            row_values = []
            for cx, cy, cw, ch in row:
                pad = 4
                cell_crop = roi[
                    cy + pad : cy + ch - pad, cx + pad : cx + cw - pad
                ]
                if cell_crop.size == 0:
                    row_values.append("")
                    continue

                cell_gray = cv2.cvtColor(cell_crop, cv2.COLOR_BGR2GRAY)
                _, cell_thresh = cv2.threshold(
                    cell_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                cell_text = pytesseract.image_to_string(
                    cell_thresh, config="--psm 6"
                ).strip()
                # Collapse internal newlines inside a single cell
                row_values.append(" ".join(cell_text.split()))
            table_data.append(row_values)

        tables.append(table_data)

        # White-out the table region so normal text OCR doesn't duplicate it
        cv2.rectangle(
            roi_no_tables, (tx, ty), (tx + tw, ty + th), (255, 255, 255), -1
        )

    return tables, roi_no_tables


def extract_text_from_boxes(pdf_path, boxes_per_page, dpi=200, pad=12):
    """
    Crops each bounding box using OpenCV, detects and extracts any tables
    (rows & columns), and extracts remaining sequential text inside each box.
    """
    doc = pymupdf.open(pdf_path)
    extracted_results = []

    for item in boxes_per_page:
        page_num = item["page"] - 1
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.h, pix.w, pix.n
        )
        img_bgr = cv2.cvtColor(
            img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR
        )

        page_texts = []
        for idx, (x, y, w, h) in enumerate(item["boxes"], start=1):
            x1 = max(0, x + pad)
            y1 = max(0, y + pad)
            x2 = min(img_bgr.shape[1], x + w - pad)
            y2 = min(img_bgr.shape[0], y + h - pad)

            roi = img_bgr[y1:y2, x1:x2]

            # 1. Detect and extract tables (rows & columns) inside the box
            tables, clean_roi = _extract_tables_from_roi(roi)

            # 2. Extract remaining non-table text sequentially
            gray = cv2.cvtColor(clean_roi, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            text = pytesseract.image_to_string(thresh, config="--psm 6").strip()

            page_texts.append(
                {
                    "box_number": idx,
                    "coords": (x, y, w, h),
                    "text": text,
                    "tables": tables,  # List of tables -> list of rows -> list of column strings
                }
            )

        extracted_results.append({"page": item["page"], "boxes": page_texts})

    return extracted_results


def process_pdf(pdf_file: str) -> str:
    # Step 1: Detect red boxes
    detected_boxes = detect_red_boxes(pdf_file, dpi=200, min_area=20000)

    # Step 2: Extract text sequentially inside each detected box
    results = extract_text_from_boxes(pdf_file, detected_boxes, dpi=200, pad=12)
    text = ""
    for page_data in results:
        text = text + (f"\n=== Page {page_data['page']} ===\n")
        for box in page_data["boxes"]:
            # print(f"[Box {box['box_number']} | Coords: {box['coords']}]")
            text=text+(box["text"])
            # print("-" * 40)
    return text




