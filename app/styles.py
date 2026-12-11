"""Theme palettes and the application-wide Qt style sheet.

The "Studio" look: warm off-white surfaces with white panels, a deep maroon
navigation rail and feature card as anchors, a single coral accent for the
current item and the main action, and monospace "instrument" read-outs for every
number. All colours live here. Widgets that paint themselves read :func:`theme`
at paint time, so switching themes only requires re-applying the style sheet and
repainting.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QColor, QFont

from utils.config import DEFAULT_THEME

MONO_FAMILY = "Consolas"


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str             # window background
    sidebar: str        # navigation rail (dark anchor)
    card: str           # panels
    card_alt: str       # tiles inside panels, tracks
    input: str
    border: str
    border_soft: str
    text: str
    text_muted: str
    text_dim: str
    accent: str         # coral: current item, main action, key numbers
    accent_hover: str
    accent_pressed: str
    accent2: str        # "phosphor" green: ready / ok / live
    viewer_bg: str      # image surfaces (always dark so boxes read well)
    feature: str        # maroon feature card
    feature_text: str
    feature_muted: str
    rail_text: str      # inactive rail icons
    rail_active: str    # active rail icon
    grid_line: str      # instrument grid on image surfaces
    success: str = "#1F8A5E"
    warning: str = "#C98A1B"
    danger: str = "#C0392B"
    dark: bool = False

    def series(self) -> list[str]:
        """Colours for summary charts: anchor, accent, ok, then quieter tones."""
        if self.dark:
            return [self.accent, self.accent2, "#FFB38A", self.warning, self.text_dim]
        return [self.feature, self.accent, self.accent2, self.warning, self.text_dim]

    def accent_soft(self, alpha: float = 0.14) -> str:
        c = QColor(self.accent)
        return f"rgba({c.red()},{c.green()},{c.blue()},{alpha})"


THEMES: dict[str, Theme] = {
    "Studio Light": Theme(
        name="Studio Light", bg="#F5F1EE", sidebar="#2E1619", card="#FFFFFF", card_alt="#F5F1EE",
        input="#FFFFFF", border="#E3D9D5", border_soft="#EBE2DE", text="#2B1C1D", text_muted="#7D6966",
        text_dim="#A8958F", accent="#E0584B", accent_hover="#E86B5F", accent_pressed="#C8473D",
        accent2="#1F8A5E", viewer_bg="#211315", feature="#3A1C20", feature_text="#FFFFFF",
        feature_muted="#D2B9B6", rail_text="#A98A87", rail_active="#FF8A7D", grid_line="#36201F"),
    "Studio Maroon": Theme(
        name="Studio Maroon", bg="#2A1417", sidebar="#1E0D10", card="#3A1C20", card_alt="#2A1417",
        input="#2F171A", border="#5A2A2F", border_soft="#4A2428", text="#F3E4E2", text_muted="#B99894",
        text_dim="#8C6F6B", accent="#FF5A4E", accent_hover="#FF7468", accent_pressed="#E2483C",
        accent2="#7FE0B4", viewer_bg="#1A0C0E", feature="#55262C", feature_text="#FFFFFF",
        feature_muted="#D9B8B4", rail_text="#A77F7C", rail_active="#FF8A7D", grid_line="#3B2024",
        success="#7FE0B4", warning="#F2C94C", danger="#FF6B5E", dark=True),
    "Studio Graphite": Theme(
        name="Studio Graphite", bg="#161618", sidebar="#0E0E10", card="#1F1F23", card_alt="#18181B",
        input="#1A1A1E", border="#33333A", border_soft="#2A2A30", text="#ECEAE8", text_muted="#9C9893",
        text_dim="#6C6964", accent="#E0584B", accent_hover="#EA6E62", accent_pressed="#C8473D",
        accent2="#4FC59A", viewer_bg="#0D0D0F", feature="#2C1A1C", feature_text="#FFFFFF",
        feature_muted="#C2AAA7", rail_text="#7C7874", rail_active="#FF8A7D", grid_line="#26262B",
        success="#4FC59A", warning="#E3B341", danger="#F0645A", dark=True),
}

_current: Theme = THEMES[DEFAULT_THEME]


def theme() -> Theme:
    return _current


def set_theme(name: str) -> Theme:
    global _current
    _current = THEMES.get(name, THEMES[DEFAULT_THEME])
    return _current


def qcolor(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def mono_font(point_size: float = 10, bold: bool = False) -> QFont:
    font = QFont(MONO_FAMILY)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def build_stylesheet(t: Theme) -> str:
    # Imported here to avoid a circular import (icons reads the current theme).
    from app.widgets.icons import colored_svg_path

    chevron = colored_svg_path("chevron-down", t.text_muted).as_posix()
    check = colored_svg_path("check-mark", "#FFFFFF").as_posix()
    soft = t.accent_soft()
    soft_strong = t.accent_soft(0.24)
    mono = MONO_FAMILY
    rail_hover = "rgba(255,255,255,0.07)"
    rail_checked = "rgba(255,138,125,0.16)"

    return f"""
* {{ outline: none; }}
QWidget {{ color: {t.text}; font-size: 10pt; }}
QMainWindow, QWidget#Central, QStackedWidget#Pages {{ background: {t.bg}; }}
QWidget#Page {{ background: {t.bg}; }}
QScrollArea, QScrollArea > QWidget > QWidget#ScrollBody {{ background: transparent; border: none; }}

/* ---------- Navigation bar ---------- */
QFrame#Sidebar {{ background: {t.sidebar}; border: none; border-radius: 18px; }}
QLabel#BarTitle {{ color: #FFFFFF; font-size: 12pt; font-weight: 600; }}
QPushButton#NavButton, QPushButton#NavIconButton {{
    border: none; border-radius: 12px; background: transparent; color: {t.rail_text};
    padding: 0 14px; min-height: 38px; max-height: 38px; font-weight: 500;
}}
QPushButton#NavIconButton {{ padding: 0; min-width: 40px; max-width: 40px; }}
QPushButton#NavButton:hover, QPushButton#NavIconButton:hover {{ background: {rail_hover}; color: #F5E9E7; }}
QPushButton#NavButton:checked, QPushButton#NavIconButton:checked {{ background: {rail_checked}; color: {t.rail_active}; font-weight: 600; }}
QLabel#RailCaption {{ font-family: {mono}; font-size: 8.5pt; color: {t.rail_text}; }}
QFrame#RailDivider {{ background: rgba(255,255,255,0.12); border: none; }}

/* ---------- Typography ---------- */
QLabel#PageTitle {{ font-size: 17pt; font-weight: 600; }}
QLabel#PageSubtitle {{ color: {t.text_muted}; font-size: 10pt; }}
QLabel#Greeting {{ font-size: 14pt; color: {t.text_muted}; }}
QLabel#CardTitle {{ font-size: 11pt; font-weight: 600; }}
QLabel#CardSubtitle, QLabel#Muted {{ color: {t.text_muted}; }}
QLabel#Dim {{ color: {t.text_dim}; font-size: 9pt; }}
QLabel#Kicker {{ font-family: {mono}; color: {t.text_muted}; font-size: 9pt; }}
QLabel#Mono {{ font-family: {mono}; }}
QLabel#MonoMuted {{ font-family: {mono}; color: {t.text_muted}; font-size: 9pt; }}
QLabel#MonoAccent {{ font-family: {mono}; color: {t.accent_pressed if not t.dark else t.accent_hover}; font-size: 9pt; }}
QLabel#MonoOk {{ font-family: {mono}; color: {t.accent2}; font-size: 9pt; }}
QLabel#StatValue {{ font-family: {mono}; font-size: 19pt; }}
QLabel#StatValueSmall {{ font-family: {mono}; font-size: 15pt; }}
QLabel#StatLabel {{ color: {t.text_muted}; font-size: 9pt; }}
QLabel#Badge {{
    font-family: {mono}; background: {soft}; color: {t.accent_pressed if not t.dark else t.accent_hover};
    border-radius: 8px; padding: 2px 8px; font-size: 9pt;
}}
QLabel#HeroTitle {{ font-size: 21pt; font-weight: 600; color: {t.feature_text}; }}
QLabel#HeroText {{ font-size: 10.5pt; color: {t.feature_muted}; }}
QLabel#FeatureTag {{
    font-family: {mono}; font-size: 9pt; color: {t.rail_active};
    background: rgba(255,255,255,0.08); border-radius: 9px; padding: 3px 10px;
}}
QLabel#FeatureMono {{ font-family: {mono}; font-size: 9pt; color: {t.feature_muted}; }}

/* ---------- Panels ---------- */
QFrame#Card {{ background: {t.card}; border: 1px solid {t.border_soft}; border-radius: 16px; }}
QFrame#CardInner {{ background: {t.card_alt}; border: none; border-radius: 10px; }}
QFrame#Hero, QFrame#Feature {{ background: {t.feature}; border: none; border-radius: 18px; }}
QFrame#ListRow {{ background: {t.card}; border: 1px solid {t.border_soft}; border-radius: 14px; }}
QFrame#ListRow:hover {{ border-color: {t.accent}; }}
QFrame#StatusChip {{ background: {t.card}; border: 1px solid {t.border_soft}; border-radius: 13px; }}
QFrame#Divider {{ background: {t.border_soft}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#CommandBar {{ background: {t.card}; border: 1px solid {t.border_soft}; border-radius: 12px; }}

/* ---------- Buttons ---------- */
QPushButton {{
    background: {t.card}; color: {t.text}; border: 1px solid {t.border};
    border-radius: 12px; padding: 7px 16px; font-weight: 500;
}}
QPushButton:hover {{ border-color: {t.accent}; }}
QPushButton:pressed {{ background: {t.card_alt}; }}
QPushButton:disabled {{ color: {t.text_dim}; border-color: {t.border_soft}; background: {t.card}; }}
QPushButton[variant="primary"], QPushButton[variant="hero"] {{
    background: {t.accent}; color: white; border: 1px solid {t.accent}; font-weight: 600;
}}
QPushButton[variant="primary"]:hover, QPushButton[variant="hero"]:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[variant="primary"]:pressed, QPushButton[variant="hero"]:pressed {{ background: {t.accent_pressed}; }}
QPushButton[variant="primary"]:disabled {{ background: {t.card_alt}; color: {t.text_dim}; border-color: {t.border_soft}; }}
QPushButton[variant="feature"] {{
    background: rgba(255,255,255,0.08); color: {t.feature_text}; border: 1px solid rgba(255,255,255,0.18);
}}
QPushButton[variant="feature"]:hover {{ background: rgba(255,255,255,0.16); border-color: rgba(255,255,255,0.3); }}
QPushButton[variant="danger"] {{ background: transparent; color: {t.danger}; border: 1px solid {t.danger}; }}
QPushButton[variant="danger"]:hover {{ background: rgba(192,57,43,0.08); }}
QPushButton[variant="danger"]:disabled {{ background: {t.card}; color: {t.text_dim}; border-color: {t.border_soft}; }}
QPushButton[variant="ghost"] {{ background: transparent; border: 1px solid transparent; color: {t.text_muted}; }}
QPushButton[variant="ghost"]:hover {{ background: {t.card_alt}; color: {t.text}; }}
QPushButton[variant="segment"] {{
    border-radius: 9px; padding: 5px 14px; background: transparent; border: none; color: {t.text_muted};
    font-family: {mono}; font-size: 9pt;
}}
QPushButton[variant="segment"]:checked {{ background: {t.feature}; color: {t.feature_text}; }}
QPushButton[variant="segment"]:hover:!checked {{ color: {t.text}; background: {t.card_alt}; }}
QFrame#Segmented {{ background: {t.card}; border: 1px solid {t.border_soft}; border-radius: 12px; }}
QPushButton#ActionTile {{
    text-align: left; padding: 14px; border-radius: 16px; background: {t.card};
    border: 1px solid {t.border_soft}; font-size: 10.5pt; font-weight: 600;
}}
QPushButton#ActionTile:hover {{ border-color: {t.accent}; }}

/* ---------- Inputs ---------- */
QComboBox, QLineEdit, QSpinBox {{
    background: {t.input}; border: 1px solid {t.border}; border-radius: 10px;
    padding: 6px 10px; min-height: 20px; selection-background-color: {t.accent};
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover {{ border-color: {t.accent}; }}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{ border-color: {t.accent}; }}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{ color: {t.text_dim}; border-color: {t.border_soft}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url("{chevron}"); width: 14px; height: 14px; }}
QComboBox QAbstractItemView {{
    background: {t.card}; border: 1px solid {t.border}; border-radius: 10px; padding: 4px;
    selection-background-color: {soft_strong}; selection-color: {t.text}; outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}

QCheckBox {{ spacing: 10px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 6px; border: 1px solid {t.border}; background: {t.input}; }}
QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url("{check}"); }}

QSlider::groove:horizontal {{ height: 4px; background: {t.card_alt if not t.dark else t.border_soft}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {t.card}; border: 2px solid {t.accent}; width: 12px; height: 12px;
    margin: -6px 0; border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{ background: {t.accent}; }}
QSlider::sub-page:horizontal:disabled {{ background: {t.border}; }}
QSlider::handle:horizontal:disabled {{ border-color: {t.border}; }}

QProgressBar {{
    background: {t.card_alt if not t.dark else t.border_soft}; border: none; border-radius: 4px;
    max-height: 8px; min-height: 8px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ border-radius: 4px; background: {t.accent}; }}

/* ---------- Tables ---------- */
QTableWidget, QTableView, QListWidget {{
    background: transparent; border: none; gridline-color: transparent;
    selection-background-color: {soft}; selection-color: {t.text};
}}
QTableWidget::item, QTableView::item {{ padding: 4px 6px; border-bottom: 1px solid {t.border_soft}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{
    background: transparent; color: {t.text_muted}; border: none; border-bottom: 1px solid {t.border};
    padding: 6px; font-family: {mono}; font-size: 8.5pt;
}}
QTableCornerButton::section {{ background: transparent; border: none; }}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t.border}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {t.text_dim}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t.border}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

/* ---------- Misc ---------- */
QToolTip {{
    background: {t.sidebar}; color: #F5E9E7; border: none; padding: 6px 9px; border-radius: 8px;
}}
QMessageBox, QDialog {{ background: {t.card}; }}
QMessageBox QLabel {{ color: {t.text}; }}
QMenu {{ background: {t.card}; border: 1px solid {t.border}; padding: 4px; border-radius: 10px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {soft}; }}
"""
