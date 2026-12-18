"""Compose a fixed island kitchen from the installed RoboCasa and Stretch assets."""

import xml.etree.ElementTree as ET


def stretch_xml(models):
    robot = ET.parse(models / "stretch.xml")
    for site in robot.findall(".//replicate[@count='360']/site[@name='lidar']"):
        site.set("rgba", "0 0 0 0")
    for sensors in robot.findall("sensor"):
        for ray in sensors.findall("rangefinder[@name='base_lidar'][@site='lidar']"):
            sensors.remove(ray)
    return robot


def add_fixture(kitchen, source, prefix, position, scale):
    # These two RoboCasa appliance models use a normalized mesh and box collisions.
    fixture = ET.parse(source)
    for item in fixture.findall("asset/*"):
        item.set("name", prefix + item.get("name"))
        if "file" in item.attrib:
            item.set("file", str(source.parent / item.get("file")))
        if "texture" in item.attrib:
            item.set("texture", prefix + item.get("texture"))
        if item.tag == "mesh":
            item.set("scale", " ".join(str(scale * float(x)) for x in item.get("scale", "1 1 1").split()))
        kitchen.find("asset").append(item)
    body = ET.SubElement(kitchen.find("worldbody"), "body", name=prefix.rstrip("_"), pos=position)
    for geom in fixture.findall("worldbody/body/body/geom"):
        visual = geom.attrib.pop("class") == "visual"
        geom.set("group", "2" if visual else "3")
        if visual:
            geom.attrib.update(contype="0", conaffinity="0")
        for key in ("mesh", "material"):
            if key in geom.attrib:
                geom.set(key, prefix + geom.get(key))
        for key in ("pos", "size"):
            if key in geom.attrib:
                geom.set(key, " ".join(str(float(x) * scale) for x in geom.get(key).split()))
        body.append(geom)
