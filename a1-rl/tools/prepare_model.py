"""Build a mesh-free A1 URDF from the vendored Unitree source.

The joints, inertial parameters and collision geometry are preserved. Visual
meshes are replaced with copies of the collision primitives for portability.
"""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def main():
    tree = ET.parse(ASSETS / "a1_original.urdf")
    root = tree.getroot()
    # The ROS-only dummy root has no inertial data. Remove its identity joint
    # so Bullet uses the trunk's inertial parameters for the floating base.
    base = root.find("./link[@name='base']")
    joint = root.find("./joint[@name='floating_base']")
    if base is None or joint is None:
        raise ValueError("Unexpected Unitree root structure")
    if joint.find("origin").get("xyz") != "0 0 0" or joint.find("origin").get("rpy") != "0 0 0":
        raise ValueError("Cannot remove a non-identity root transform")
    root.remove(base)
    root.remove(joint)
    for link in root.findall("link"):
        # Unitree's shoulder links are fixed, massless frames without inertia.
        # Without an explicit inertial element Bullet assigns each 1 kg.
        if link.find("inertial") is None:
            if not link.get("name", "").endswith("_thigh_shoulder"):
                raise ValueError("Unexpected link without inertia: " + link.get("name", ""))
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value="0")
            ET.SubElement(inertial, "inertia", ixx="0", ixy="0", ixz="0",
                          iyy="0", iyz="0", izz="0")
        for visual in link.findall("visual"):
            link.remove(visual)
        name = link.get("name", "")
        color = "0.24 0.28 0.34 1" if name == "trunk" else "0.68 0.70 0.73 1"
        if name.endswith("_foot"):
            color = "0.13 0.13 0.13 1"
        for collision in link.findall("collision"):
            visual = deepcopy(collision)
            visual.tag = "visual"
            material = ET.SubElement(visual, "material", name="display_" + name)
            ET.SubElement(material, "color", rgba=color)
            link.append(visual)
    ET.indent(tree, space="  ")
    tree.write(ASSETS / "a1.urdf", encoding="utf-8", xml_declaration=True)
    print("Wrote", ASSETS / "a1.urdf")


if __name__ == "__main__":
    main()
