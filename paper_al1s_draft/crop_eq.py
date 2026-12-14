import fitz, sys, re
doc = fitz.open(sys.argv[1]); out = sys.argv[2]
targets = [(7,'(7)'),(10,'(15)'),(15,'(20)'),(20,'(31)'),(30,'(41)'),(30,'(43)'),(32,'(48)'),(32,'(49)')]
for pg, num in targets:
    page = doc[pg-1]
    hits = page.search_for(num)
    hits = [h for h in hits if h.x0 > 470]
    if not hits:
        print(pg, num, 'not found'); continue
    r = hits[0]
    clip = fitz.Rect(60, r.y0-45, 540, r.y1+45)
    pix = page.get_pixmap(dpi=150, clip=clip)
    name = f"{out}/crop_p{pg}_{num.strip('()')}.png"
    pix.save(name); print(name)