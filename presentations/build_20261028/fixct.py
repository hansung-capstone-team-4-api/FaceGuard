import sys, zipfile, shutil
src, out = sys.argv[1:3]
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == '[Content_Types].xml' and b'Extension="jpg"' not in data:
            data = data.replace(b'<Default Extension="xml"', b'<Default Extension="jpg" ContentType="image/jpeg"/><Default Extension="xml"', 1)
        zo.writestr(it, data)
