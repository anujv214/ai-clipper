# Fonts

By default, `config.py` uses **DejaVu Sans** (widely available on Linux/Google Colab via `fonts-dejavu-core`).

If you want to use a custom bold sans-serif font (e.g., **Montserrat ExtraBold**, **Inter Bold**, or **Poppins Bold**):
1. Drop the `.ttf` / `.otf` file into this `assets/fonts/` folder.
2. Install or copy it to `~/.local/share/fonts/` (and run `fc-cache -fv` on Linux/Colab).
3. Update `font_name` inside `CAPTION_PRESETS` in `config.py`.
