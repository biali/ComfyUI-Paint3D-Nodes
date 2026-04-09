import os
import cv2
import json
import torch
import trimesh
from loguru import logger


def _triangulate_face_indices(vidx, vtidx):
    """Fan triangulation for convex n-gons; vidx/vtidx length n >= 3."""
    tris_v = []
    tris_vt = []
    for k in range(1, len(vidx) - 1):
        tris_v.append([vidx[0], vidx[k], vidx[k + 1]])
        tris_vt.append([vtidx[0], vtidx[k], vtidx[k + 1]])
    return tris_v, tris_vt


def import_obj(mesh_path, device):
    """Load OBJ with separate UV indices (Kaolin-compatible layout)."""
    vertices = []
    uvs = []
    faces = []
    face_uvs = []

    with open(mesh_path, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "vt":
                uvs.append([float(parts[1]), float(parts[2])])
            elif tag == "f":
                vidx = []
                vtidx = []
                for corner in parts[1:]:
                    sub = corner.split("/")
                    vidx.append(int(sub[0]) - 1)
                    if len(sub) > 1 and sub[1] != "":
                        vtidx.append(int(sub[1]) - 1)
                    else:
                        vtidx.append(-1)
                if len(vidx) < 3:
                    continue
                tv, tvt = _triangulate_face_indices(vidx, vtidx)
                faces.extend(tv)
                face_uvs.extend(tvt)

    if not vertices:
        raise ValueError(f"No vertices in OBJ: {mesh_path}")

    v_tensor = torch.tensor(vertices, dtype=torch.float32, device=device)
    f_tensor = torch.tensor(faces, dtype=torch.int64, device=device)

    if not uvs or all(all(i < 0 for i in row) for row in face_uvs):
        return v_tensor, f_tensor, None, None

    uv_tensor = torch.tensor(uvs, dtype=torch.float32, device=device)
    ft_tensor = torch.tensor(face_uvs, dtype=torch.int64, device=device)
    if (ft_tensor < 0).any():
        logger.warning("Some faces missing UV indices; setting vt/ft to None for xatlas path.")
        return v_tensor, f_tensor, None, None

    return v_tensor, f_tensor, uv_tensor, ft_tensor


def import_off(mesh_path, device):
    mesh = trimesh.load(mesh_path, file_type="off", force="mesh", process=False)
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh.faces, dtype=torch.int64, device=device)
    return vertices, faces, None, None


class Mesh:
    def __init__(self, mesh_path, device, target_scale=1.0, mesh_dy=0.0,
                 remove_mesh_part_names=None, remove_unsupported_buffers=None, intermediate_dir=None):
        # from https://github.com/threedle/text2mesh
        self.material_cvt, self.material_num, org_mesh_path, is_convert = None, 1, mesh_path, False
        merge_texture_path = None
        if not mesh_path.endswith(".obj") and not mesh_path.endswith(".off"):
            if mesh_path.endswith(".gltf"):
                mesh_path = self.preprocess_gltf(mesh_path, remove_mesh_part_names, remove_unsupported_buffers)
            mesh_temp = trimesh.load(mesh_path, force='mesh', process=True, maintain_order=True)
            mesh_path = os.path.splitext(mesh_path)[0] + "_cvt.obj"
            mesh_temp.export(mesh_path)
            merge_texture_path = os.path.join(os.path.dirname(mesh_path), "material_0.png")
            if os.path.exists(merge_texture_path):
                self.material_cvt = cv2.imread(merge_texture_path)
                self.material_num = self.material_cvt.shape[1] // self.material_cvt.shape[0]
            logger.info("Converting current mesh model to obj file with {} material~".format(self.material_num))
            is_convert = True

        if mesh_path.endswith(".obj"):
            self.vertices, self.faces, self.vt, self.ft = import_obj(mesh_path, device)
        elif mesh_path.endswith(".off"):
            self.vertices, self.faces, self.vt, self.ft = import_off(mesh_path, device)
        else:
            raise ValueError(f"{mesh_path} extension not implemented in mesh reader.")

        self.mesh_path = mesh_path
        self.normalize_mesh(target_scale=target_scale, mesh_dy=mesh_dy)

        if is_convert and intermediate_dir is not None:
            if not os.path.exists(intermediate_dir):
                os.makedirs(intermediate_dir)
            if os.path.exists(os.path.splitext(org_mesh_path)[0] + "_removed.gltf"):
                os.system("mv {} {}".format(os.path.splitext(org_mesh_path)[0] + "_removed.gltf", intermediate_dir))
            if mesh_path.endswith("_cvt.obj"):
                os.system("mv {} {}".format(mesh_path, intermediate_dir))
            os.system("mv {} {}".format(os.path.join(os.path.dirname(mesh_path), "material.mtl"), intermediate_dir))
            if merge_texture_path is not None and os.path.exists(merge_texture_path):
                os.system("mv {} {}".format(os.path.join(os.path.dirname(mesh_path), "material_0.png"), intermediate_dir))

    def preprocess_gltf(self, mesh_path, remove_mesh_part_names, remove_unsupported_buffers):
        with open(mesh_path, "r") as fr:
            gltf_json = json.load(fr)
            if remove_mesh_part_names is not None:
                temp_primitives = []
                for primitive in gltf_json["meshes"][0]["primitives"]:
                    if_append, material_id = True, primitive["material"]
                    material_name = gltf_json["materials"][material_id]["name"]
                    for remove_mesh_part_name in remove_mesh_part_names:
                        if material_name.find(remove_mesh_part_name) >= 0:
                            if_append = False
                            break
                    if if_append:
                        temp_primitives.append(primitive)
                gltf_json["meshes"][0]["primitives"] = temp_primitives
                logger.info("Deleting mesh with materials named '{}' from gltf model ~".format(remove_mesh_part_names))

            if remove_unsupported_buffers is not None:
                temp_buffers = []
                for buffer in gltf_json["buffers"]:
                    if_append = True
                    for unsupported_buffer in remove_unsupported_buffers:
                        if buffer["uri"].find(unsupported_buffer) >= 0:
                            if_append = False
                            break
                    if if_append:
                        temp_buffers.append(buffer)
                gltf_json["buffers"] = temp_buffers
                logger.info("Deleting unspported buffers within uri {} from gltf model ~".format(remove_unsupported_buffers))
            updated_mesh_path = os.path.splitext(mesh_path)[0] + "_removed.gltf"
            with open(updated_mesh_path, "w") as fw:
                json.dump(gltf_json, fw, indent=4)
        return updated_mesh_path

    def normalize_mesh(self, target_scale=1.0, mesh_dy=0.0):

        verts = self.vertices
        center = verts.mean(dim=0)
        verts = verts - center
        scale = torch.max(torch.norm(verts, p=2, dim=1))
        verts = verts / scale
        verts *= target_scale
        verts[:, 1] += mesh_dy
        self.vertices = verts
