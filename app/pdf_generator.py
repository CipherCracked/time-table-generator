# ================================================================
# pdf_generator.py — FINAL VERSION with Faculty Timetables
# - Batch timetables (with lunch)
# - Faculty timetables (lectures and practicals only, no lunch)
# - Horizontal practical spans
# - Safe SPAN handling
# - Auto-scale table to fit A4 landscape (KeepInFrame)
# ================================================================

import logging
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, PageBreak, KeepInFrame
)
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

# ------------------------------------------------------------
# FONT
# ------------------------------------------------------------
try:
    pdfmetrics.registerFont(TTFont("DejaVuSans", "DejaVuSans.ttf"))
    base_font = "DejaVuSans"
except Exception:
    base_font = None

styles = getSampleStyleSheet()
if base_font:
    for n in ["BodyText", "Normal", "Heading1", "Heading2"]:
        if n in styles:
            styles[n].fontName = base_font

# Reduce size slightly for better fit
styles["BodyText"].fontSize = 7
styles["Normal"].fontSize = 7
styles["Heading1"].fontSize = 12


# ============================================================
# SAFE TABLE BUILDER (NO SPANNING ERRORS)
# ============================================================
def build_safe_table(data, style_commands, colWidths, repeatRows=1):
    """Safely constructs a ReportLab table without span crashes."""

    if not data:
        return Table([[""]], colWidths=colWidths or [100], repeatRows=repeatRows)

    # Rectangularize
    nrows = len(data)
    ncols = max(len(r) for r in data)
    rect = [list(r) + [""] * (ncols - len(r)) for r in data]

    safe_style = []
    for cmd in (style_commands or []):
        op = cmd[0] if isinstance(cmd, tuple) else None

        if op == "SPAN":
            try:
                (_, (c1, r1), (c2, r2)) = cmd
                if (
                    0 <= r1 < nrows
                    and 0 <= r2 < nrows
                    and 0 <= c1 < ncols
                    and 0 <= c2 < ncols
                ):
                    safe_style.append(cmd)
                else:
                    logger.warning("Dropping invalid SPAN: %r", cmd)
            except Exception:
                logger.warning("Bad SPAN: %r", cmd)
        else:
            safe_style.append(cmd)

    # Build
    try:
        t = Table(rect, colWidths=colWidths, repeatRows=repeatRows)
        t.setStyle(TableStyle(safe_style))
        return t
    except:
        pass

    # Retry without spans
    try:
        no_span = [c for c in safe_style if c[0] != "SPAN"]
        t = Table(rect, colWidths=colWidths, repeatRows=repeatRows)
        t.setStyle(TableStyle(no_span))
        return t
    except:
        pass

    return Table([["Table failed"]], colWidths=[100])


# ============================================================
# BATCH TIMETABLE GENERATOR (with lunch)
# ============================================================
def generate_batch_timetable(batch, batch_df, elements, styles):
    """Generate timetable for a single batch."""
    
    # Title
    elements.append(Paragraph(f"<b>Batch: {batch}</b>", styles["Heading1"]))
    elements.append(Paragraph("<br/>", styles["Normal"]))

    # Unique slots
    try:
        unique_slots = sorted(batch_df["Slot"].unique(), key=lambda x: int(x))
    except:
        unique_slots = list(batch_df["Slot"].unique())

    # Convert slot number → time range
    slot_times = {}
    for _, r in batch_df.iterrows():
        slot_times[int(r["Slot"])] = r.get("Time", f"Slot {r['Slot']}")

    header = ["Time/Day"] + [slot_times[s] for s in unique_slots]

    # Days
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    map_by_day_slot = {
        (r["Day"], r["Slot"]): r for _, r in batch_df.iterrows()
    }

    # Build table data
    data = [header]
    for day in days:
        row = [day]
        for slot in unique_slots:
            key = (day, slot)
            if key in map_by_day_slot:
                r = map_by_day_slot[key]
                txt = f"{r['Subject']}<br/>{r['Faculty']}<br/>{r['Room']}"
                row.append(Paragraph(txt, styles["BodyText"]))
            else:
                row.append("")
        data.append(row)

    # Practical spanning (horizontal only)
    spans = []
    for ri in range(1, len(data)):
        day_val = data[ri][0]
        for ci in range(1, len(data[0])):
            cell = data[ri][ci]
            if not isinstance(cell, Paragraph):
                continue
            t = cell.text.lower()
            if "lab" in t or "(lab" in t:
                slot_val = unique_slots[ci - 1]
                row_df = map_by_day_slot.get((day_val, slot_val))
                duration = int(row_df["Duration"]) if row_df is not None else 1
                start_col = ci
                end_col = ci + duration - 1
                if end_col < len(data[0]):
                    spans.append((ri, start_col, ri, end_col))

    # Style commands
    style_cmds = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#CDE5FF")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]

    # Lunch highlight
    for r in range(1, len(data)):
        for c in range(1, len(data[0])):
            cell = data[r][c]
            if isinstance(cell, Paragraph):
                txt = cell.text.lower()
                if "lunch" in txt or "🍴" in txt:
                    style_cmds.append(
                        ("BACKGROUND", (c, r), (c, r), colors.HexColor("#FFF2CC"))
                    )

    # Add spans
    for (sr, sc, er, ec) in spans:
        style_cmds.append(("SPAN", (sc, sr), (ec, er)))
        style_cmds.append(("VALIGN", (sc, sr), (ec, er), "MIDDLE"))

    # Column widths
    col_widths = [80] + [90] * (len(header) - 1)

    # Build table
    table = build_safe_table(
        data=data,
        style_commands=style_cmds,
        colWidths=col_widths,
        repeatRows=1,
    )

    # Auto-scale to fit page
    table_wrapped = KeepInFrame(
        maxWidth=760,
        maxHeight=500,
        content=[table],
        hAlign='LEFT'
    )

    elements.append(table_wrapped)
    elements.append(PageBreak())


# ============================================================
# FACULTY TIMETABLE GENERATOR (no lunch)
# ============================================================
def generate_faculty_timetable(faculty, faculty_df, all_slots, slot_times_global, elements, styles):
    """Generate timetable for a single faculty (lectures and practicals only)."""
    
    # Filter out lunch breaks
    faculty_df = faculty_df[faculty_df["Type"] != "lunch"].copy()
    
    if faculty_df.empty:
        return
    
    # Title
    elements.append(Paragraph(f"<b>Faculty: {faculty}</b>", styles["Heading1"]))
    elements.append(Paragraph("<br/>", styles["Normal"]))

    # Use ALL slots from the timetable (not just faculty's occupied slots)
    unique_slots = all_slots

    # Use global slot times (so all faculties show same slots)
    header = ["Time/Day"] + [slot_times_global[s] for s in unique_slots]

    # Days
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    map_by_day_slot = {
        (r["Day"], r["Slot"]): r for _, r in faculty_df.iterrows()
    }

    # Build table data
    data = [header]
    for day in days:
        row = [day]
        for slot in unique_slots:
            key = (day, slot)
            if key in map_by_day_slot:
                r = map_by_day_slot[key]
                txt = f"{r['Subject']}<br/>{r['Batch']}<br/>{r['Room']}"
                row.append(Paragraph(txt, styles["BodyText"]))
            else:
                row.append("")
        data.append(row)

    # Practical spanning (horizontal only)
    spans = []
    for ri in range(1, len(data)):
        day_val = data[ri][0]
        for ci in range(1, len(data[0])):
            cell = data[ri][ci]
            if not isinstance(cell, Paragraph):
                continue
            t = cell.text.lower()
            if "lab" in t or "(lab" in t:
                slot_val = unique_slots[ci - 1]
                row_df = map_by_day_slot.get((day_val, slot_val))
                duration = int(row_df["Duration"]) if row_df is not None else 1
                start_col = ci
                end_col = ci + duration - 1
                if end_col < len(data[0]):
                    spans.append((ri, start_col, ri, end_col))

    # Style commands
    style_cmds = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F5E9")),  # Green for faculty
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]

    # Add spans
    for (sr, sc, er, ec) in spans:
        style_cmds.append(("SPAN", (sc, sr), (ec, er)))
        style_cmds.append(("VALIGN", (sc, sr), (ec, er), "MIDDLE"))

    # Column widths
    col_widths = [80] + [90] * (len(header) - 1)

    # Build table
    table = build_safe_table(
        data=data,
        style_commands=style_cmds,
        colWidths=col_widths,
        repeatRows=1,
    )

    # Auto-scale to fit page
    table_wrapped = KeepInFrame(
        maxWidth=760,
        maxHeight=500,
        content=[table],
        hAlign='LEFT'
    )

    elements.append(table_wrapped)
    elements.append(PageBreak())


# ============================================================
# MAIN PDF GENERATOR
# ============================================================
def generate_batch_timetables_pdf(timetable_df, save_path, *args, **kwargs):
    """
    Generates PDF with:
    1. All batch timetables (with lunch)
    2. All faculty timetables (lectures and practicals only, no lunch)
    
    Compatible with app.py calling:
        generate_batch_timetables_pdf(df, save_path, working_days=...)
    """

    if "working_days" in kwargs:
        logger.info("Ignored working_days argument in pdf generator")

    if timetable_df is None or timetable_df.empty:
        raise ValueError("Empty timetable_df")

    required = {"Batch", "Day", "Slot", "Subject", "Faculty", "Room", "Duration"}
    missing = required - set(timetable_df.columns)
    if missing:
        raise ValueError(f"Missing columns in timetable_df: {missing}")

    doc = SimpleDocTemplate(
        save_path,
        pagesize=landscape(A4),
        leftMargin=20,
        rightMargin=20,
        topMargin=20,
        bottomMargin=20,
    )

    elements = []

    # ========================================
    # SECTION 1: BATCH TIMETABLES (with lunch)
    # ========================================
    elements.append(Paragraph("<b>BATCH TIMETABLES</b>", styles["Heading1"]))
    elements.append(Paragraph("<br/><br/>", styles["Normal"]))
    
    batches = sorted(timetable_df["Batch"].astype(str).unique())
    
    for batch in batches:
        batch_df = timetable_df[timetable_df["Batch"].astype(str) == str(batch)]
        if batch_df.empty:
            continue
        generate_batch_timetable(batch, batch_df, elements, styles)

    # ========================================
    # SECTION 2: FACULTY TIMETABLES (no lunch)
    # ========================================
    elements.append(Paragraph("<b>FACULTY TIMETABLES</b>", styles["Heading1"]))
    elements.append(Paragraph("<br/><br/>", styles["Normal"]))
    
    # Get ALL slots and their time mappings from the entire timetable
    # (so all faculties show the same complete slot structure)
    try:
        all_slots = sorted(timetable_df["Slot"].unique(), key=lambda x: int(x))
    except:
        all_slots = list(timetable_df["Slot"].unique())
    
    slot_times_global = {}
    for _, r in timetable_df.iterrows():
        slot_times_global[int(r["Slot"])] = r.get("Time", f"Slot {r['Slot']}")
    
    # Get all unique faculties (excluding "-" which is for lunch)
    all_faculties = sorted(
        timetable_df[
            (timetable_df["Faculty"] != "-") & 
            (timetable_df["Type"] != "lunch")
        ]["Faculty"].unique()
    )
    
    for faculty in all_faculties:
        faculty_df = timetable_df[timetable_df["Faculty"] == faculty]
        if faculty_df.empty:
            continue
        generate_faculty_timetable(faculty, faculty_df, all_slots, slot_times_global, elements, styles)

    # Build PDF
    doc.build(elements)
    return save_path