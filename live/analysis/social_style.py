"""Shared look of the social-media maps (tram_race.py, tram_lights_map.py): Bahnschrift for matplotlib."""
import ta_config as C


def bahnschrift():
    """matplotlib only sees the default weight of a variable font: cut static weights of Windows' Bahnschrift into _cache
    (Microsoft font - never commit them)."""
    from matplotlib import font_manager as fm
    d = C.CACHE / "fonts"; d.mkdir(parents=True, exist_ok=True)
    for w in (400, 600, 700):
        f = d / f"bahnschrift_{w}.ttf"
        if not f.exists():
            from fontTools.ttLib import TTFont
            from fontTools.varLib import instancer
            t = instancer.instantiateVariableFont(TTFont(r"C:\Windows\Fonts\bahnschrift.ttf"), {"wght": w, "wdth": 100})
            for n in list(t["name"].names):
                if n.nameID in (16, 17, 21, 22, 25):
                    t["name"].removeNames(nameID=n.nameID)
            sub = {400: "Regular", 600: "SemiBold", 700: "Bold"}[w]
            for i, v in ((1, "Bahnschrift Race"), (2, sub), (4, f"Bahnschrift Race {sub}"), (6, f"BahnschriftRace-{sub}")):
                t["name"].setName(v, i, 3, 1, 0x409); t["name"].setName(v, i, 1, 0, 0)
            t["OS/2"].usWeightClass = w; t.save(f)
        fm.fontManager.addfont(str(f))
    return ["Bahnschrift Race"]
