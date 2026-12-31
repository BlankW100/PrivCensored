"""Clicks through the Darkroom mockup and checks that everything works.

    pip install playwright
    python check.py [path to Chrome] [folder for screenshots]
"""
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE = (Path(__file__).parent / "index.html").resolve()
CHROME = sys.argv[1] if len(sys.argv) > 1 else "/usr/bin/google-chrome"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/ui_shots")
SHOTS.mkdir(parents=True, exist_ok=True)
SIZES = [(1180, 700), (1280, 720), (1440, 900), (1920, 1080)]
failed, passed = [], 0


def ok(what, good, info=""):
    global passed
    if good:
        passed += 1
    else:
        failed.append(what)
    print("ok  " if good else "FAIL", what, "" if good else info)


class Page:
    def __init__(self, browser, size, touch=None):
        self.p = browser.new_page(viewport={"width": size[0], "height": size[1]})
        self.errors, self.requests = [], []
        self.p.on("console", lambda m: self.errors.append(m.text) if m.type in ("error", "warning") else None)
        self.p.on("pageerror", lambda e: self.errors.append(str(e)))
        self.p.on("request", lambda r: self.requests.append(r.url) if not r.url.startswith(("file:", "data:")) else None)
        self.p.goto(PAGE.as_uri())
        self.p.wait_for_timeout(400)

    def js(self, code):
        return self.p.evaluate(code)

    def who(self, number):
        return self.js(f"JSON.parse(JSON.stringify(get({number})))")

    def open(self, name):
        self.p.click(f".file[data-f={name}]")
        self.p.wait_for_timeout(150)

    def key(self, *keys):
        for key in keys:
            self.p.keyboard.press(key)
        self.p.wait_for_timeout(60)

    def cover(self, number):
        """Where a cover is on the screen: middle, size and grips."""
        return self.js(f"""(()=>{{const b=cv.getBoundingClientRect(),f=F(),fr=frame(f,get({number}),f.video?f.t:0),c=toScreen(fr.x,fr.y);
            return{{x:c.x+b.left,y:c.y+b.top,w:fr.w*V.s,h:fr.h*V.s,a:fr.a,grips:handles(fr).map(k=>({{...k,x:k.x+b.left,y:k.y+b.top}}))}}}})()""")

    def drag(self, x0, y0, x1, y1, up=True):
        m = self.p.mouse
        m.move(x0, y0)
        m.down()
        for i in range(1, 7):
            m.move(x0 + (x1 - x0) * i / 6, y0 + (y1 - y0) * i / 6)
        if up:
            m.up()
        self.p.wait_for_timeout(80)

    def at(self, number, time):
        """The place of a moment in someone's lane."""
        return self.js(f"""(()=>{{const b=document.querySelector('.lane[data-id="{number}"] .tr').getBoundingClientRect();
            return[b.left+{time}*pps(),b.top+b.height/2]}})()""")

    def pixels(self):
        self.p.wait_for_timeout(60)
        return self.js("(()=>{paint();const k=size(mk(1),cv.width/2,cv.height/2);k.x.drawImage(cv,0,0,k.c.width,k.c.height);const d=k.x.getImageData(0,0,k.c.width,k.c.height).data;let h=0;for(let i=0;i<d.length;i+=4)h=(h*31+d[i]*3+d[i+1]*5+d[i+2])>>>0;return h})()")

    def text(self, css):
        return self.p.inner_text(css)


def photos(b):
    g = Page(b, (1440, 900)); p = g.p
    ok("five files, 3 photos and 2 videos", g.js("files.length===5&&files.filter(f=>f.video).length===2"))
    ok("no lanes for a photo", not p.is_visible("#time"))
    d0 = g.js("files[4].done"); p.wait_for_timeout(1500)
    ok("the search goes on", g.js("files[4].done") > d0 and "%" in g.text(".file[data-f=street]"))
    # list
    p.click("#filter [data-f=face]"); ok("filter Faces", p.locator(".item").count() == 3)
    p.click("#filter [data-f=body]"); ok("filter 18+", p.locator(".item").count() == 1)
    p.click("#filter [data-f=all]"); ok("filter All", p.locator(".item").count() == 4)
    p.click(".item [data-sw='1']"); ok("switch to visible", g.who(1)["cov"] == [] and "Visible" in g.text(".item[data-id='1']"))
    p.click(".item [data-sw='1']"); ok("switch to covered", g.who(1)["cov"] == [[0, 1]])
    p.click(".item [data-pick='1']"); p.click(".item [data-pick='3']", modifiers=["Control"])
    ok("Ctrl chooses several", g.js("[...S.sel].sort().join()") == "1,3" and p.is_visible("#multi"))
    p.click("#multi [data-m='1']"); ok("cover several at once", bool(g.who(3)["cov"]) and bool(g.who(1)["cov"]))
    p.click(".item [data-pick='1']"); p.click(".item [data-pick='4']", modifiers=["Shift"])
    ok("Shift chooses a row", g.js("S.sel.size") == 4)
    g.key("v"); ok("V for several", g.js("F().people.slice(0,4).every(p=>!p.cov.length)"))
    g.key("Control+z", "Control+z"); ok("undo twice", g.who(3)["cov"] == [] and bool(g.who(1)["cov"]))
    g.key("Control+Shift+z"); ok("redo", bool(g.who(3)["cov"])); g.key("Control+z")
    # picture
    c = g.cover(2); p.mouse.click(c["x"], c["y"])
    ok("click in the picture chooses in the list", p.locator(".item.on").get_attribute("data-id") == "2")
    ok("own look is shown for someone who has one", "Only Face 2" in g.text("[data-scope=one]") and p.get_attribute("[data-style=bar]", "aria-pressed") == "true")
    c = g.cover(1); p.mouse.click(c["x"], c["y"])
    c = g.cover(1); g.drag(c["x"], c["y"], c["x"] + 60, c["y"] + 20); n = g.cover(1)
    ok("drag moves a cover", abs(n["x"] - c["x"] - 60) < 3 and abs(n["y"] - c["y"] - 20) < 3, (c["x"], n["x"]))
    k = n["grips"][3]; g.drag(k["x"], k["y"], k["x"] + 25, k["y"] + 15); m = g.cover(1)
    ok("a corner makes it larger", m["w"] > n["w"] + 40 and m["h"] > n["h"] + 20)
    k = next(k for k in m["grips"] if k["k"] == "turn"); g.drag(k["x"], k["y"], k["x"] + 70, k["y"] + 25); t = g.cover(1)
    ok("the round handle turns it", .2 < t["a"] < 1.5, t["a"])
    g.key("Control+z", "Control+z", "Control+z"); ok("undo of move, size and turn", g.who(1)["keys"] == [])
    c = g.cover(1); p.mouse.dblclick(c["x"], c["y"]); ok("double-click leaves visible", g.who(1)["cov"] == [])
    c = g.cover(1); p.wait_for_timeout(400); p.mouse.dblclick(c["x"], c["y"]); ok("double-click covers again", bool(g.who(1)["cov"]))
    seen = set()
    for style in g.js("Object.keys(STYLES)"):
        p.click(f"[data-style={style}]"); seen.add(g.pixels())
        ok(f"style {style} opens its settings", p.get_attribute(f"[data-style={style}]", "aria-pressed") == "true")
    ok("every style looks different", len(seen) == 7, len(seen))
    p.click("[data-style=mosaic]")
    for area in ("eyes", "mouth", "both", "full"):
        p.select_option("#area", area); seen.add(g.pixels())
    ok("every area looks different", len(seen) >= 10, len(seen))
    for cell in ("hex", "dots", "square"):
        p.select_option("#cell", cell); seen.add(g.pixels())
    ok("every pattern looks different", len(seen) >= 12, len(seen))
    # numbers
    look = "F().look.face"
    p.click("#n-blocks"); p.keyboard.type("20"); g.key("Enter"); ok("type a number, Enter", g.js(look + ".blocks") == 20 and p.input_value("#r-blocks") == "20")
    p.keyboard.type("999"); g.key("Enter"); ok("too large is limited", g.js(look + ".blocks") == 40 and p.input_value("#n-blocks") == "40")
    g.key("ArrowDown"); ok("arrow key steps by 1", g.js(look + ".blocks") == 39)
    g.key("Shift+ArrowDown"); ok("Shift and arrow steps more", g.js(look + ".blocks") == 34)
    g.key("Tab", "Tab"); ok("Tab reaches the next number", g.js("document.activeElement.id") == "n-size")
    p.keyboard.type("abc"); g.key("Enter"); ok("letters are refused", g.js(look + ".size") == 100 and p.input_value("#n-size") == "100")
    p.click("#n-size"); p.keyboard.type("cvn "); ok("shortcuts sleep while typing", bool(g.who(1)["cov"])); g.key("Escape")
    p.fill("#n-size", "150"); p.click("h1"); ok("leaving the field applies", g.js(look + ".size") == 150)
    ok("every slider has a number", g.js("[...document.querySelectorAll('input[type=range]')].every(r=>r.closest('.num').querySelector('.val input'))"))
    box = p.locator("#r-size").bounding_box(); p.mouse.move(box["x"] + 40, box["y"] + 8); before = g.js("JSON.stringify(F().look)")
    p.mouse.wheel(0, 200); p.locator("#area").hover(); p.mouse.wheel(0, 200); p.wait_for_timeout(150); p.click("#n-opacity"); p.mouse.wheel(0, 200); p.wait_for_timeout(100)
    ok("the wheel never changes a setting", g.js("JSON.stringify(F().look)") == before)
    box = p.locator("#r-opacity").bounding_box(); p.mouse.click(box["x"] + box["width"] / 2, box["y"] + 10); ok("a slider can be dragged too", 45 <= g.js(look + ".opacity") <= 55)
    # scope and panels
    p.click("[data-scope=one]"); p.click("[data-style=solid]"); ok("This one only", g.who(1)["own"]["effect"] == "solid" and g.js(look + ".effect") == "mosaic")
    p.click("#same"); ok("same look as the others", g.who(1)["own"] is None)
    p.click("[data-fold=body]"); ok("one panel closes the other", p.locator(".pan.open").count() == 1 and p.is_visible(".pan.body .pb"))
    p.click("[data-on=body]"); ok("18+ can be turned off", g.js("covers(F(),get(4)).length") == 0); p.click("[data-on=body]")
    p.click("[data-fold=search]"); ok("search panel", p.is_visible("#mod") and p.is_visible("#n-power"))
    # view
    a = g.pixels(); g.key("b"); ok("before shows no covers", g.pixels() != a and p.is_visible("#before")); g.key("b"); ok("after is the same again", g.pixels() == a)
    p.mouse.move(700, 400); p.mouse.wheel(0, -400); p.wait_for_timeout(80); ok("the wheel zooms the picture", g.js("S.view.z") > 1.3); g.key("0"); ok("fit", g.js("S.view.z") == 1)
    g.key("f"); ok("only the picture", not p.is_visible(".look") and p.is_visible("#cv")); p.wait_for_timeout(200); g.key("Escape"); p.wait_for_timeout(250); ok("Esc goes back", p.is_visible(".look"))
    # draw
    g.open("pier"); n = g.js("F().people.length"); b2 = g.js("(()=>{const b=cv.getBoundingClientRect(),c=toScreen(690,352);return[c.x+b.left,c.y+b.top,V.s]})()")
    g.key("d"); ok("draw mode", p.is_visible("#drawbar")); r = 17 * b2[2]; g.drag(b2[0] - r, b2[1] - r, b2[0] + r, b2[1] + r)
    ok("a drawn box is a new cover", g.js("F().people.length") == n + 1 and abs(g.cover(3)["w"] - 2 * r) < 2 and "Face 3" in g.text("#items"))
    g.key("Delete"); ok("Delete removes it", g.js("F().people.length") == n); g.key("Control+z"); ok("undo brings it back", g.js("F().people.length") == n + 1)
    g.open("museum"); p.click("#n-sens"); p.keyboard.type("80"); g.key("Enter"); ok("finds more", p.locator(".item").count() == 5)
    p.click("#useall"); ok("one look for all files", g.js("files.every(f=>f.look.face.blocks===files[0].look.face.blocks)"))
    # help
    p.click("h1"); g.key("?"); ok("shortcut sheet", p.is_visible("#keys")); p.screenshot(path=SHOTS / "keys.png"); g.key("c"); g.key("Escape"); ok("Esc closes it", not p.is_visible("#keys"))
    p.click("#exportb"); p.click("[data-x=all]"); p.screenshot(path=SHOTS / "export.png"); p.click("[data-x=go]"); p.wait_for_timeout(500); ok("export shows progress", p.is_visible(".prog"))
    p.wait_for_selector("text=nothing was saved", timeout=20000); ok("export says it is pretend", True); p.click("#export [data-x=close].go")
    p.click("#tryx"); ok("the list closes", not p.is_visible("#try")); p.click("#tryb"); ok("and opens again", p.is_visible("#try"))
    ok("photos: no errors", not g.errors, g.errors); ok("photos: no requests", not g.requests, g.requests); p.close()


def videos(b):
    g = Page(b, (1440, 900)); p = g.p; g.open("party")
    ok("lanes for a video", p.is_visible("#time") and p.locator(".lane").count() == 4)
    ok("38 seconds", g.js("F().dur") == 38 and "0:38" in g.text("#dur"))
    t0 = g.js("F().t"); a = g.pixels(); g.key("Space"); p.wait_for_timeout(700); g.key("Space"); t1 = g.js("F().t")
    ok("Space plays and pauses", .3 < t1 - t0 < 1.4 and not g.js("S.playing") and g.pixels() != a, t1 - t0)
    p.select_option("#speed", "4"); g.key("Space"); p.wait_for_timeout(700); g.key("Space"); ok("4x is faster", g.js("F().t") - t1 > 1.8, g.js("F().t") - t1); p.select_option("#speed", "1")
    fps = g.js("new Promise(r=>{F().t=12;S.playing=true;let n=0,s=performance.now();const f=()=>{n++;const d=performance.now()-s;d>1500?(S.playing=false,playUI(),r(n/d*1000)):requestAnimationFrame(f)};f()})")
    cost = g.js("(()=>{const s=performance.now();for(let i=0;i<30;i++)paint();return(performance.now()-s)/30})()")
    print(f"     {fps:.0f} pictures a second, {cost:.1f} ms to queue one"); ok("smooth enough", cost < 16, cost)
    p.click("#clock"); p.keyboard.type("0:28"); g.key("Enter"); ok("type a time", g.js("F().t") == 28); p.keyboard.type("99"); g.key("Enter"); ok("time is limited", 37.9 < g.js("F().t") < 38)
    p.click("h1"); g.key("Home"); ok("Home", g.js("F().t") == 0); g.key("ArrowRight"); ok("5 seconds on", g.js("F().t") == 5); g.key(".", ".", ","); ok("frame by frame", abs(g.js("F().t") - 5.04) < .001)
    x, y = g.at(2, 20); p.mouse.click(x, y); ok("click a lane to jump and choose", abs(g.js("F().t") - 20) < .1 and g.js("S.first") == 2 and p.locator(".item.on").get_attribute("data-id") == "2")
    k = p.locator("#knob").bounding_box(); g.drag(k["x"] + 1, k["y"] + 12, k["x"] - 240, k["y"] + 12); ok("drag the playhead", g.js("F().t") < 12)
    # checks
    ok("3 moments to check", "3 to check" in g.text("#left") and p.locator(".ck").count() == 3)
    g.key("Home", "n"); ok("N goes to the first", g.js("S.check&&S.check.id") == 2 and p.is_visible("#note"), g.js("[S.check,F().t,document.activeElement.tagName]")); g.key("m"); ok("mark as checked", p.locator(".ck").count() == 2 and p.locator(".ok").count() == 1)
    p.click("#next"); ok("the button goes to the next one", g.js("S.check.id") == 1); g.key("c"); ok("C covers it", g.who(1)["cov"] == [[2, 31]] and p.locator(".ck").count() == 1)
    p.wait_for_timeout(100); x = g.cover(1); g.key("n", "v"); ok("V leaves it visible", g.who(4)["cov"] == [[22.4, 32.6]] and p.locator(".ck").count() == 0 and not p.is_visible("#next"))
    g.key("Control+z", "Control+z", "Control+z"); ok("undo opens them again", p.locator(".ck").count() == 3)
    # a part of a lane
    a, b2 = g.at(3, 14), g.at(3, 18); g.drag(*a, *b2); part = g.js("S.part"); ok("drag over a part", part and abs(part["a"] - 14) < .15 and abs(part["b"] - 18) < .15, part)
    p.screenshot(path=SHOTS / "part.png")
    p.click("[data-act=c]"); c = g.who(3)["cov"]; ok("cover only a part", len(c) == 1 and abs(c[0][0] - 14) < .15 and "Partly" in g.text(".item[data-id='3']"), c)
    a, b2 = g.at(2, 20), g.at(2, 24); g.drag(*a, *b2); g.key("v"); ok("leave a part visible", len(g.who(2)["cov"]) == 2)
    g.js("F().t=22;redraw()"); ok("the picture follows the lane", not g.js("covered(F(),get(2),22)") and g.js("covered(F(),get(2),19)")); g.key("Escape")
    # ends
    p.locator(".item [data-pick='4']").click(); h = p.locator(".lane[data-id='4'] .hd").last.bounding_box(); x, y = h["x"] + 7, h["y"] + 10; w = g.js("pps()")
    g.drag(x, y, x + 1.4 * w, y); e = g.who(4)["cov"][0][1]; ok("drag an end to make a cover longer", 33.6 < e < 34.4, e)
    g.key("Control+z"); ok("undo of the end", g.who(4)["cov"][0][1] == 32.6)
    p.locator(".lane[data-id='4'] .hd").last.focus(); g.key("ArrowRight"); ok("arrow keys move an end", abs(g.who(4)["cov"][0][1] - 32.64) < .001)
    # moved by hand
    p.click("h1"); ok("diamonds", p.locator(".key").count() == 2)
    g.js("F().t=5;S.first=1;S.sel=new Set([1]);all()"); c = g.cover(1); g.drag(c["x"], c["y"], c["x"] + 25, c["y"]); ok("moving a cover makes a diamond", p.locator(".lane[data-id='1'] .key").count() == 1)
    g.js("seek(9)"); c = g.cover(1); g.drag(c["x"], c["y"], c["x"] - 50, c["y"]); ok("the cover glides between two", g.js("(()=>{const k=get(1).keys;const m=nudge(get(1),7).dx;return m<Math.max(k[0].dx,k[1].dx)&&m>Math.min(k[0].dx,k[1].dx)})()"))
    p.locator(".lane[data-id='1'] .key").first.click(); ok("click a diamond to go there", g.js("F().t") == 5); g.key("Delete"); ok("remove a diamond", len(g.who(1)["keys"]) == 1)
    # zoom
    x, y = g.at(1, 10); p.mouse.move(x, y); p.keyboard.down("Control"); p.mouse.wheel(0, -500); p.keyboard.up("Control"); p.wait_for_timeout(100)
    ok("Ctrl and wheel zoom the timeline", g.js("S.tz") > 2 and abs(g.at(1, 10)[0] - x) < 4, g.at(1, 10)[0] - x)
    s = g.js("$('tl').scrollLeft"); p.mouse.wheel(0, 200); p.wait_for_timeout(120); ok("the wheel scrolls it", g.js("$('tl').scrollLeft") > s); p.screenshot(path=SHOTS / "zoomed.png")
    p.click("#tzi"); p.click("#tzo"); p.click("#tfit"); ok("fit all", g.js("S.tz") == 1)
    # height and fold
    h0 = p.locator("#time").bounding_box()["height"]; r = p.locator("#grip").bounding_box(); g.drag(r["x"] + 400, r["y"] + 5, r["x"] + 400, r["y"] - 80); ok("higher lanes", p.locator("#time").bounding_box()["height"] > h0 + 50)
    p.click("#foldtl"); ok("the lanes fold away", p.locator(".lane").count() == 0 and p.is_visible("#ruler")); p.click("#foldtl")
    # draw in a video
    g.js("seek(28)"); q = g.js("(()=>{const b=cv.getBoundingClientRect(),q=SCENES.party.cast.gus.at(28),c=toScreen(q.x,q.y);return[c.x+b.left,c.y+b.top,q.r*V.s*1.2]})()"); g.key("d"); g.drag(q[0] - q[2], q[1] - q[2], q[0] + q[2], q[1] + q[2])
    ok("a drawn box gets a lane and follows", p.locator(".lane").count() == 5 and g.js("frame(F(),get(5),24).x-frame(F(),get(5),28).x") > 100); p.screenshot(path=SHOTS / "drawn.png")
    # full screen
    g.key("f"); p.wait_for_timeout(300); ok("full screen keeps the time line", p.is_visible("#ruler") and not p.is_visible(".look")); p.screenshot(path=SHOTS / "full.png"); g.key("Escape"); p.wait_for_timeout(300)
    # still searching
    g.open("street"); ok("not searched yet is shown", p.locator(".sp.wait").count() >= 1 and "Searching" in g.text("#foundt")); p.screenshot(path=SHOTS / "searching.png")
    g.js("F().done=.995"); p.wait_for_timeout(1400); ok("the search ends", g.js("F().status") == "ready" and p.locator(".lane").count() == 3 and p.locator(".sp.wait").count() == 0)
    ok("videos: no errors", not g.errors, g.errors); ok("videos: no requests", not g.requests, g.requests); p.close()


def rough(b):
    """What a careless or a very precise person runs into."""
    g = Page(b, (1440, 900)); p = g.p; m = p.mouse; look = "F().look.face"
    said = lambda: g.text("#toast")
    ok("small pictures show the emoji covers", g.js("(()=>{const px=c=>[...c.getContext('2d').getImageData(0,0,256,132).data],b=document.createElement('canvas');fileThumb(b,files[3]);const x=px(b);return px(document.querySelector('.file[data-f=garden] canvas')).filter((v,i)=>Math.abs(v-x[i])>40).length<20})()"))
    p.click(".item [data-pick='1']"); c = g.cover(1); g.drag(c["x"], c["y"], 100, -200); ok("a cover cannot be lost outside the picture", g.js("(()=>{const f=frame(F(),get(1),0);return f.x>-20&&f.y>-20})()")); g.key("Control+z")
    for text in ("1e9", "4-2", "--5", "12 3", "0x1F"):
        p.fill("#n-size", text); g.key("Enter")
        ok(f"{text} is not taken for a number", g.js(look + ".size") == 100 and p.input_value("#n-size") == "100" and "Type a number" in said())
    for text, value in (("-5", 50), ("9" * 400, 250), ("", 250), ("120%", 120), ("99,6", 100)):
        p.fill("#n-size", text); g.key("Enter"); ok(f"size {text[:6] or 'empty'} becomes {value}", g.js(look + ".size") == value)
    p.locator("#r-size").focus(); p.wait_for_timeout(1000); n = g.js("undoS.length"); g.key("ArrowRight"); p.wait_for_timeout(1000); g.key("ArrowRight"); ok("slider keys with a pause are two steps to undo", g.js("undoS.length") == n + 2)
    p.click("#area"); p.select_option("#area", "eyes"); p.wait_for_timeout(50); g.key("v"); ok("shortcuts work after choosing from a list", g.js(look + ".area") == "eyes" and g.who(1)["cov"] == []); g.key("Control+z", "Control+z")
    p.click("[data-style=bar]"); p.click("#btext"); g.key("Escape"); ok("Esc leaves a text field", g.js("document.activeElement===document.body"))
    p.click("[data-style=solid]"); p.click("[data-scope=one]"); p.fill("#n-size", "140"); g.key("Enter"); ok("own look by number shows the way back", p.is_visible("#same") and g.js("document.activeElement.id") == "n-size")
    p.click("#same"); ok("then changes count for all again", p.get_attribute("[data-scope=all]", "aria-pressed") == "true")
    p.fill("#n-size", "50"); g.key("Enter"); ok("a small cover is not called full", "small or see-through" in g.text("#privacy"))
    p.fill("#n-sens", "80"); g.key("Enter"); p.click(".item [data-pick='5']"); p.click("[data-scope=one]"); p.fill("#n-sens", "50"); g.key("Enter"); ok("no look for someone who is gone", "Face 4" not in g.text("[data-scope=one]") and p.get_attribute("[data-scope=all]", "aria-pressed") == "true")
    strip = "[...document.querySelector('.file[data-f=pier] canvas').getContext('2d').getImageData(0,0,256,132).data]"; far = lambda x, y: sum(abs(i - j) > 40 for i, j in zip(x, y)); a = g.js(strip); p.click("#useall"); p.wait_for_timeout(300); c = g.js(strip); g.key("Control+z"); p.wait_for_timeout(300); ok("undo of one look for all, also in the small pictures", far(a, c) > 500 and not far(a, g.js(strip)))
    p.click("[data-fold=search]"); p.click("#again"); p.click("#exportb"); ok("export names the file that is searched", "museum.jpg is still" in g.text("#export")); g.key("Escape")
    # keys in the middle of a drag
    g.open("pier"); start = g.js("JSON.stringify(files.map(take))"); c = g.cover(1); g.drag(c["x"], c["y"], c["x"] + 30, c["y"], up=False); g.key("ArrowRight", "Control+z", "v"); m.move(c["x"] + 50, c["y"]); m.up(); p.wait_for_timeout(60)
    ok("keys wait while a cover is dragged", g.js("F().id") == "pier" and len(g.who(1)["keys"]) == 1 and bool(g.who(1)["cov"])); g.key("Control+z"); ok("and undo is exact", g.js("JSON.stringify(files.map(take))") == start)
    g.key("d"); p.mouse.move(700, 400); p.wait_for_timeout(50); ok("the pressed Draw button can be read", g.js("(()=>{const s=getComputedStyle($('draw'));return s.backgroundColor!==s.color&&s.backgroundColor==='rgb(230, 232, 233)'})()"))
    p.hover("#draw"); ok("also under the mouse", g.js("getComputedStyle($('draw')).backgroundColor") == "rgb(230, 232, 233)")
    g.drag(500, 300, 560, 360, up=False); g.key("Escape"); m.move(600, 400); m.up(); ok("Esc stops drawing", not p.is_visible("#drawbar") and g.js("F().people.length") == 2)
    # videos
    g.open("party"); g.open("museum"); ok("an old message does not stay", not g.js("$('toast').classList.contains('on')")); g.open("party")
    p.click("[data-on=face]"); g.key("Home", "n", "c"); ok("no false 'covered' when faces are off", "turned off" in said() and g.js("openChecks().length") == 3)
    x, y = g.at(1, 5); x2, _ = g.at(1, 8); g.drag(x, y, x2, y); g.key("v"); ok("off: V changes only the part", len(g.who(1)["cov"]) == 3)
    g.js("seek(28)"); g.key("d"); q = g.js("(()=>{const b=cv.getBoundingClientRect(),q=SCENES.party.cast.gus.at(28),c=toScreen(q.x,q.y);return[c.x+b.left,c.y+b.top,q.r*V.s]})()"); g.drag(q[0] - q[2], q[1] - q[2], q[0] + q[2], q[1] + q[2]); ok("off: a drawn box says it is not covered", "not covered" in said())
    g.key("Control+z", "Control+z", "Control+z"); g.key("d", "Space"); p.wait_for_timeout(100); g.drag(q[0] - q[2], q[1] - q[2], q[0] + q[2], q[1] + q[2], up=False); ok("drawing stops the video", not g.js("S.playing")); m.up(); g.key("Escape")
    g.js("while(undoS.length)undo()"); g.open("party"); a, b2 = g.at(3, 14), g.at(3, 18); g.drag(*a, *b2); g.key("c")
    ok("a part covers those pictures and no others", g.js("""(()=>{const f=F(),p=get(3),all=f.people;S.sel.clear();for(let i=295;i<640;i++){f.t=i/25;const q=poseOf(f,p,f.t),c=toScreen(q.x,q.y),r=q.r*V.s*.6;if(c.x<0||c.x>V.w)continue;
        const g=()=>cx.getImageData((c.x-r)*V.d,(c.y-r)*V.d,2*r,2*r).data.join();S.before=true;paint();const a=g();S.before=false;f.people=[p];paint();f.people=all;if((a!==g())!==(f.t>=14&&f.t<18))return false}return true})()"""), g.who(3)["cov"])
    p.click(".item [data-pick='4']"); p.locator(".lane[data-id='4'] .hd").last.focus(); g.key("ArrowLeft"); ok("one bare picture counts as partly", "Partly" in g.text(".item[data-id='4']"))
    g.key("f"); p.wait_for_timeout(200); ok("no dead button in full screen", not p.is_visible("#foldtl")); g.key("Escape"); p.wait_for_timeout(200)
    # a video that is still searched
    g.open("street"); p.click(".item [data-pick='1']"); ok("no end to drag at the edge of the search", p.locator(".lane[data-id='1'] .hd").count() == 1)
    g.js("seek(20)"); g.key("]"); ok("no part where nothing was searched", g.js("S.part") is None)
    p.click("#n-size"); p.keyboard.type("7"); g.js("F().done=.999"); p.wait_for_timeout(900); p.keyboard.type("5"); ok("typing goes on when the search ends", p.input_value("#n-size") == "75"); g.key("Enter"); ok("and counts", g.js("lookOf(F(),get(1)).size") == 75)
    g.errors = [e for e in g.errors if "willReadFrequently" not in e]  # from reading the pixels above
    ok("rough use: no errors", not g.errors, g.errors); ok("rough use: no requests", not g.requests, g.requests); p.close()
    # the white line around what the keyboard is on
    g = Page(b, (1180, 700)); p = g.p; p.click("#tryx"); g.open("party"); p.click(".item [data-pick='1']"); cut = []
    for _ in range(75):
        p.keyboard.press("Tab")
        found = g.js("""(()=>{const e=document.activeElement,r=e.getBoundingClientRect(),s=getComputedStyle(e),o=(parseFloat(s.outlineWidth)||0)+(parseFloat(s.outlineOffset)||0);if(e===document.body||e.id==='clock'||e.closest('.val'))return'';if(s.outlineStyle==='none')return'none: '+e.id;
            for(let q=e.parentElement;q;q=q.parentElement){if(getComputedStyle(q).overflowY==='visible')continue;const b=q.getBoundingClientRect();if(r.left-o<b.left-.5||r.top-o<b.top-.5||r.right+o>b.right+.5||r.bottom+o>b.bottom+.5)return'cut: '+(e.dataset.k||e.id)}return''})()""")
        if found: cut.append(found)
    ok("keyboard focus can always be seen", not cut, cut); p.close()


CLIPPED = """[...document.querySelectorAll('button,input,select,label,h1,h2,p')].filter(e=>e.checkVisibility()&&!e.closest('.sr,#tl,.items,.files,.pb')).filter(e=>{
  const r=e.getBoundingClientRect();return r.left<-1||r.top<-1||r.right>innerWidth+1||r.bottom>innerHeight+1||(e.tagName==='BUTTON'&&!e.matches('.file,.pick,.fold')&&e.scrollWidth>e.clientWidth+1)}).map(e=>e.id||e.textContent.slice(0,30))"""
OVERLAP = """(()=>{const l=[...document.querySelectorAll('.bar button,.bar input,.bar select,.bar .tn,.tb button,.tb .what,header button,header .tag')].filter(e=>e.checkVisibility()).map(e=>[e.id||e.textContent,e.getBoundingClientRect()]),o=[];
  for(let i=0;i<l.length;i++)for(let j=i+1;j<l.length;j++){const a=l[i][1],b=l[j][1];if(a.left<b.right-1&&b.left<a.right-1&&a.top<b.bottom-1&&b.top<a.bottom-1)o.push(l[i][0]+' / '+l[j][0])}return o})()"""
SMALL = "[...document.querySelectorAll('body *')].filter(e=>e.checkVisibility()&&[...e.childNodes].some(n=>n.nodeType===3&&n.data.trim())&&parseFloat(getComputedStyle(e).fontSize)<12).map(e=>e.textContent)"
NAMELESS = "[...document.querySelectorAll('button,input,select')].filter(e=>!(e.getAttribute('aria-label')||e.textContent.trim()||(e.labels&&e.labels.length))).map(e=>e.outerHTML.slice(0,90))"


def sizes(b):
    for size in SIZES:
        g = Page(b, size); p = g.p; tag = f"{size[0]}x{size[1]}"
        for name in ("photo", "video"):
            if name == "video":
                p.click("#tryx"); g.open("party"); g.key("n"); p.wait_for_timeout(2600)
            p.screenshot(path=SHOTS / f"{name}_{tag}.png")
            for what, code in (("nothing is cut off", CLIPPED), ("nothing overlaps", OVERLAP), ("no tiny text", SMALL), ("every control has a name", NAMELESS)):
                found = g.js(code); ok(f"{tag} {name}: {what}", not found, found)
            ok(f"{tag} {name}: the page does not scroll", g.js("document.documentElement.scrollHeight<=innerHeight&&document.documentElement.scrollWidth<=innerWidth"))
        ok(f"{tag}: no errors, no requests", not g.errors and not g.requests, (g.errors, g.requests)); p.close()


def sandbox(b):
    """Inside a frame that may run scripts and nothing else."""
    p = b.new_page(viewport={"width": 1440, "height": 900}); errors = []; p.on("pageerror", lambda e: errors.append(str(e)))
    with tempfile.TemporaryDirectory() as folder:
        outer = Path(folder) / "frame.html"
        outer.write_text(f'<body style="margin:0"><iframe sandbox="allow-scripts" src="{PAGE.as_uri()}" style="border:0;width:1440px;height:900px"></iframe>')
        p.goto(outer.as_uri()); p.wait_for_timeout(900)
    f = p.frames[1]; f.click(".file[data-f=party]"); f.click("#full"); p.wait_for_timeout(200); hidden = not f.is_visible(".look"); f.click("#full"); f.click("#exportb")
    ok("works in a sandboxed frame", hidden and f.is_visible("#export") and not errors, errors); p.close()


with sync_playwright() as play:
    browser = play.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
    for part in (photos, videos, rough, sizes, sandbox):
        part(browser)
    browser.close()
print(f"\n{passed} ok, {len(failed)} failed", *failed, sep="\n  ")
sys.exit(bool(failed))
