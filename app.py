# ============================================================
# 画面OCRツール — 領域スクショ → AIでテキスト抽出（純テキスト出力）
# ------------------------------------------------------------
# 画面の任意の領域をドラッグで選択し、その画像をAIに送って
# テキストだけを抽出する。結果は装飾なしのプレーンテキスト。
# 対応バックエンド: OpenAI / Google Gemini / Ollama(ローカル)
#
# APIキーは同フォルダの api_keys.json から読み込む（git には含めない）:
#   {"openai_api_key": "sk-...", "gemini_api_key": "..."}
# ============================================================

import wx
import threading
from PIL import ImageGrab
import io
import base64
import json
import os
import sys
import platform
import requests as req_lib   # Ollama モデル一覧取得用

from openai import OpenAI

# Windows のディスプレイスケーリングのズレ対策
if platform.system() == 'Windows':
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

# ==========================================
# モデル定義
# ==========================================
OPENAI_MODELS = ["gpt-4o", "gpt-4o-mini"]
GEMINI_MODELS = ["gemini-2.5-flash"]

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_PLACEHOLDER = "（Ollamaモデルを取得中...）"

# ==========================================
# APIキー読み込み（同階層の api_keys.json）
# ==========================================
def load_api_config():
    if getattr(sys, 'frozen', False):
        base_path = os.path.dirname(sys.executable)
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_path, "api_keys.json")
    if not os.path.exists(config_path):
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"api_keys.json の読み込みに失敗しました: {e}")
        return {}

# ==========================================
# Ollama モデル一覧取得＆ビジョン判定
# ==========================================
VISION_MODEL_KEYWORDS = [
    "llava", "vision", "moondream", "bakllava", "minicpm-v",
    "llama3.2-vision", "llava-llama3", "llava-phi3", "cogvlm",
    "internvl", "qwen-vl", "yi-vl", "deepseek-vl"
]

def is_vision_model(model_entry: dict) -> bool:
    """Ollama のモデルがビジョン対応か判定（families に clip/mllama、または名前一致）。"""
    name = model_entry.get("name", "").lower()
    families = model_entry.get("details", {}).get("families", [])
    if isinstance(families, list):
        if any(f in ("clip", "mllama") for f in families):
            return True
    return any(kw in name for kw in VISION_MODEL_KEYWORDS)

def get_ollama_models(base_url=OLLAMA_BASE_URL, timeout=5):
    """インストール済み Ollama モデルを [(display, raw, is_vision), ...] で返す。失敗時は空。"""
    try:
        resp = req_lib.get(f"{base_url}/api/tags", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            result = []
            for m in data.get("models", []):
                raw = m.get("name", "")
                vision = is_vision_model(m)
                display = f"\U0001F441 {raw}" if vision else f"\U0001F4AC {raw}"
                result.append((display, raw, vision))
            return result
    except Exception:
        pass
    return []

# ==========================================
# 領域選択フレーム（全画面オーバーレイ）
# ==========================================
class SelectRegionFrame(wx.Frame):
    def __init__(self, parent, callback):
        super().__init__(parent, style=wx.NO_BORDER | wx.STAY_ON_TOP)
        self.callback = callback
        self.start_pos = self.end_pos = None
        self.SetSize(wx.GetDisplaySize())
        self.SetTransparent(64)
        self.SetBackgroundColour(wx.Colour(0, 0, 0))
        self.SetCursor(wx.Cursor(wx.CURSOR_CROSS))
        self.ShowFullScreen(True)
        self.Bind(wx.EVT_LEFT_DOWN, self.on_mouse_down)
        self.Bind(wx.EVT_LEFT_UP, self.on_mouse_up)
        self.Bind(wx.EVT_MOTION, self.on_mouse_drag)
        self.Bind(wx.EVT_PAINT, self.on_paint)

    def on_mouse_down(self, event):
        self.start_pos = event.GetPosition()
        self.end_pos = self.start_pos
        self.CaptureMouse()
        self.Refresh()

    def on_mouse_drag(self, event):
        if event.LeftIsDown():
            self.end_pos = event.GetPosition()
            self.Refresh()

    def on_mouse_up(self, event):
        if self.HasCapture():
            self.ReleaseMouse()
        if self.start_pos and self.end_pos:
            x = min(self.start_pos.x, self.end_pos.x)
            y = min(self.start_pos.y, self.end_pos.y)
            w = abs(self.end_pos.x - self.start_pos.x)
            h = abs(self.end_pos.y - self.start_pos.y)
            self.Destroy()
            self.callback(wx.Rect(x, y, w, h))

    def on_paint(self, event):
        if self.start_pos and self.end_pos:
            dc = wx.PaintDC(self)
            cyan = wx.Colour(0, 160, 230)
            dc.SetPen(wx.Pen(cyan, 2))
            dc.SetBrush(wx.Brush(wx.Colour(cyan.Red(), cyan.Green(), cyan.Blue(), 60)))
            x = min(self.start_pos.x, self.end_pos.x)
            y = min(self.start_pos.y, self.end_pos.y)
            w = abs(self.end_pos.x - self.start_pos.x)
            h = abs(self.end_pos.y - self.start_pos.y)
            dc.DrawRectangle(x, y, w, h)

# ==========================================
# メインウィンドウ
# ==========================================
class ScreenshotTextExtractor(wx.Frame):
    def __init__(self):
        super().__init__(None, title="画面OCRツール（領域→テキスト抽出）", size=(820, 680))
        self._ollama_vision_models = set()
        self._ollama_raw_names = []
        panel = wx.Panel(self)
        vbox = wx.BoxSizer(wx.VERTICAL)

        # ---- 1. AIサービス ----
        hbox_svc = wx.BoxSizer(wx.HORIZONTAL)
        hbox_svc.Add(wx.StaticText(panel, label="1. AIサービス:"),
                     flag=wx.CENTER | wx.LEFT, border=10)
        self.service_choice = wx.Choice(
            panel, choices=["OpenAI", "Gemini (Google)", "Ollama (ローカル)"])
        self.service_choice.SetSelection(0)
        self.service_choice.Bind(wx.EVT_CHOICE, self.on_service_change)
        hbox_svc.Add(self.service_choice, proportion=1,
                     flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=10)
        vbox.Add(hbox_svc, flag=wx.EXPAND | wx.TOP, border=10)

        # ---- 2. モデル選択 ----
        hbox_mdl = wx.BoxSizer(wx.HORIZONTAL)
        hbox_mdl.Add(wx.StaticText(panel, label="2. モデル選択:"),
                     flag=wx.CENTER | wx.LEFT, border=10)
        self.model_choice = wx.Choice(panel, choices=list(OPENAI_MODELS))
        self.model_choice.SetSelection(0)
        hbox_mdl.Add(self.model_choice, proportion=1,
                     flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=10)
        self.btn_refresh_ollama = wx.Button(panel, label="↻ 更新", size=(60, -1))
        self.btn_refresh_ollama.Bind(wx.EVT_BUTTON, self.on_refresh_ollama)
        self.btn_refresh_ollama.Enable(False)
        hbox_mdl.Add(self.btn_refresh_ollama, flag=wx.CENTER | wx.RIGHT, border=10)
        vbox.Add(hbox_mdl, flag=wx.EXPAND | wx.TOP, border=10)

        # ---- 3. Ollama URL（Ollama選択時のみ使用） ----
        hbox_ollama = wx.BoxSizer(wx.HORIZONTAL)
        hbox_ollama.Add(wx.StaticText(panel, label="   Ollama URL:"),
                        flag=wx.CENTER | wx.LEFT, border=10)
        self.ollama_url_ctrl = wx.TextCtrl(panel, value=OLLAMA_BASE_URL)
        self.ollama_url_ctrl.Enable(False)
        hbox_ollama.Add(self.ollama_url_ctrl, proportion=1,
                        flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=10)
        vbox.Add(hbox_ollama, flag=wx.EXPAND | wx.TOP, border=4)

        # ---- ステータス ----
        self.status_label = wx.StaticText(panel, label="  準備完了")
        self.status_label.SetForegroundColour(wx.Colour(80, 80, 80))
        vbox.Add(self.status_label, flag=wx.EXPAND | wx.LEFT | wx.TOP, border=10)

        # ---- スキャンボタン ----
        self.btn_screenshot = wx.Button(panel, label="\U0001F4F7  領域を指定してスキャン開始")
        self.btn_screenshot.Bind(wx.EVT_BUTTON, self.on_screenshot)
        vbox.Add(self.btn_screenshot, flag=wx.EXPAND | wx.ALL, border=10)

        # ---- 結果テキスト ----
        self.text_ctrl = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        vbox.Add(self.text_ctrl, proportion=1, flag=wx.EXPAND | wx.ALL, border=10)

        panel.SetSizer(vbox)
        self.Centre()
        self.Show()

    # ----- サービス切り替え -----
    def on_service_change(self, event):
        service = self.service_choice.GetStringSelection()
        self.model_choice.Clear()
        if "OpenAI" in service:
            self.model_choice.AppendItems(list(OPENAI_MODELS))
            self.btn_refresh_ollama.Enable(False)
            self.ollama_url_ctrl.Enable(False)
        elif "Gemini" in service:
            self.model_choice.AppendItems(list(GEMINI_MODELS))
            self.btn_refresh_ollama.Enable(False)
            self.ollama_url_ctrl.Enable(False)
        elif "Ollama" in service:
            self.btn_refresh_ollama.Enable(True)
            self.ollama_url_ctrl.Enable(True)
            self._ollama_vision_models = set()
            self.model_choice.AppendItems([OLLAMA_PLACEHOLDER])
            threading.Thread(target=self._load_ollama_models, daemon=True).start()
        if self.model_choice.GetCount() > 0:
            self.model_choice.SetSelection(0)

    # ----- Ollama モデル一覧の非同期取得 -----
    def _load_ollama_models(self):
        base_url = self.ollama_url_ctrl.GetValue().strip() or OLLAMA_BASE_URL
        model_entries = get_ollama_models(base_url)
        wx.CallAfter(self._update_ollama_model_list, model_entries, base_url)

    def _update_ollama_model_list(self, model_entries, base_url):
        if "Ollama" not in self.service_choice.GetStringSelection():
            return
        self.model_choice.Clear()
        if model_entries:
            vision_entries = [(d, r, v) for d, r, v in model_entries if v]
            text_entries = [(d, r, v) for d, r, v in model_entries if not v]
            sorted_entries = vision_entries + text_entries
            self._ollama_vision_models = {r for d, r, v in sorted_entries if v}
            self._ollama_raw_names = [r for d, r, v in sorted_entries]
            self.model_choice.AppendItems([d for d, r, v in sorted_entries])
            self.model_choice.SetSelection(0)
            self.status_label.SetLabel(
                f"  Ollama 接続OK | ビジョン: {len(vision_entries)}  "
                f"テキスト専用: {len(text_entries)}  合計: {len(model_entries)}")
        else:
            self._ollama_vision_models = set()
            self._ollama_raw_names = []
            self.model_choice.AppendItems(["（モデルが見つかりません）"])
            self.model_choice.SetSelection(0)
            self.status_label.SetLabel(f"  Ollama に接続できません ({base_url})")

    def on_refresh_ollama(self, event):
        self.model_choice.Clear()
        self.model_choice.AppendItems([OLLAMA_PLACEHOLDER])
        self.model_choice.SetSelection(0)
        self.status_label.SetLabel("  Ollamaモデル一覧を更新中...")
        threading.Thread(target=self._load_ollama_models, daemon=True).start()

    # ----- スクリーンショット -----
    def on_screenshot(self, event):
        self.text_ctrl.SetValue("領域を選択してください...")
        SelectRegionFrame(None, self.capture_region)

    def capture_region(self, rect):
        if rect.Width < 5 or rect.Height < 5:
            return
        self.text_ctrl.SetValue("画像を解析中...")
        threading.Thread(target=self.process_region, args=(rect,), daemon=True).start()

    # ----- AI処理メイン -----
    def process_region(self, rect):
        try:
            service = self.service_choice.GetStringSelection()
            model_sel = self.model_choice.GetStringSelection()

            if model_sel in (OLLAMA_PLACEHOLDER, "（モデルが見つかりません）"):
                wx.CallAfter(self.text_ctrl.SetValue,
                             "モデルが選択されていません。Ollamaの起動を確認し「更新」を押してください。")
                return

            config = load_api_config()

            # ---- 画像キャプチャ ----
            image = ImageGrab.grab(
                bbox=(rect.x, rect.y, rect.x + rect.Width, rect.y + rect.Height))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            img_bytes = buffer.getvalue()
            base64_image = base64.b64encode(img_bytes).decode("utf-8")

            system_prompt = (
                "You are a precise OCR engine. "
                "Extract ALL text from the image exactly as it appears. "
                "Rules:\n"
                "- Preserve every line break at the same position as in the image.\n"
                "- Preserve indentation (spaces/tabs) exactly as shown.\n"
                "- Preserve blank lines between paragraphs or code blocks.\n"
                "- Do NOT add explanations, comments, markdown fences, or any text not present in the image.\n"
                "- Do NOT reformat, reorder, or summarize.\n"
                "- If the image contains no text, output nothing at all."
            )
            user_prompt_text = (
                "Extract the text from this image. "
                "Reproduce the exact layout: every line break, indent, and blank line must match the original. "
                "Output only the extracted text, nothing else."
            )

            result_text = ""

            # ============================
            # OpenAI
            # ============================
            if "OpenAI" in service:
                client = OpenAI(api_key=config.get("openai_api_key"), timeout=30.0)
                response = client.chat.completions.create(
                    model=model_sel,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "text", "text": user_prompt_text},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                        ]}
                    ],
                    max_tokens=2048
                )
                result_text = response.choices[0].message.content

            # ============================
            # Gemini (Google)
            # ============================
            elif "Gemini" in service:
                try:
                    from google import genai as google_genai
                    from google.genai import types as genai_types
                    g_client = google_genai.Client(api_key=config.get("gemini_api_key"))
                    response = g_client.models.generate_content(
                        model=model_sel,
                        contents=[
                            genai_types.Content(
                                role="user",
                                parts=[
                                    genai_types.Part(text=user_prompt_text),
                                    genai_types.Part.from_bytes(
                                        data=img_bytes, mime_type="image/png")
                                ]
                            )
                        ],
                        config=genai_types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            max_output_tokens=2048
                        )
                    )
                    result_text = response.text
                except ImportError:
                    import google.generativeai as genai_old
                    genai_old.configure(api_key=config.get("gemini_api_key"))
                    model_obj = genai_old.GenerativeModel(
                        model_name=model_sel, system_instruction=system_prompt)
                    resp = model_obj.generate_content(
                        [user_prompt_text, {"mime_type": "image/png", "data": img_bytes}])
                    try:
                        result_text = resp.text
                    except ValueError:
                        result_text = ""

            # ============================
            # Ollama (ローカル / OpenAI互換)
            # ============================
            elif "Ollama" in service:
                ollama_base = self.ollama_url_ctrl.GetValue().strip() or OLLAMA_BASE_URL
                model_idx = self.model_choice.GetSelection()
                if 0 <= model_idx < len(self._ollama_raw_names):
                    raw_model = self._ollama_raw_names[model_idx]
                else:
                    raw_model = model_sel.replace("\U0001F441 ", "").replace("\U0001F4AC ", "").strip()

                if self._ollama_vision_models and raw_model not in self._ollama_vision_models:
                    wx.CallAfter(
                        self.text_ctrl.SetValue,
                        f"「{raw_model}」はテキスト専用モデルです。\n"
                        "画像OCRにはビジョン対応モデルが必要です（例: ollama pull llava）。\n"
                        "導入後「更新」を押してください。")
                    return

                client = OpenAI(api_key="ollama", base_url=f"{ollama_base}/v1", timeout=120.0)
                response = client.chat.completions.create(
                    model=raw_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "text", "text": user_prompt_text},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                        ]}
                    ],
                    max_tokens=2048
                )
                result_text = response.choices[0].message.content

            if not result_text or not result_text.strip():
                result_text = "（テキストが抽出されませんでした。選択領域に文字が写っているか確認してください。）"

            wx.CallAfter(self.text_ctrl.SetValue, result_text)

        except Exception as e:
            wx.CallAfter(
                self.text_ctrl.SetValue,
                f"【エラー発生】\n{str(e)}\n\n"
                "APIキー（api_keys.json）や Ollama の起動状態を確認してください。")


if __name__ == "__main__":
    app = wx.App()
    ScreenshotTextExtractor()
    app.MainLoop()
