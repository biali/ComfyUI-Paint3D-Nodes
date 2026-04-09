"""
Rendering without Kaolin: Kaolin-compatible camera math + nvdiffrast rasterization
(same backend Kaolin uses when nvdiffrast is installed) and texture sampling.
"""
import torch
import torch.nn.functional as F
import numpy as np
import trimesh

import nvdiffrast.torch as dr

# --- cached GL context (one per device) ---
_glctx_cache = {}


def _get_glctx(device):
    d = torch.device(device)
    if d.type != "cuda":
        raise RuntimeError(
            "ComfyUI-Paint3D-Nodes rasterizer requires CUDA with nvdiffrast (no Kaolin CPU path).")
    key = (d.type, d.index if d.index is not None else 0)
    if key not in _glctx_cache:
        _glctx_cache[key] = dr.RasterizeCudaContext(device=d)
    return _glctx_cache[key]


# --- homogeneous helpers (Kaolin intrinsics.py) ---

def _up_to_homogeneous(vectors: torch.Tensor) -> torch.Tensor:
    if vectors.shape[-1] == 4:
        return vectors
    return torch.cat([vectors, torch.ones_like(vectors[..., 0:1])], dim=-1)


def _down_from_homogeneous(homogeneous_vectors: torch.Tensor) -> torch.Tensor:
    return homogeneous_vectors[..., :-1] / homogeneous_vectors[..., -1:]


# --- legacy extrinsics (Kaolin legacy.py) ---

def generate_transformation_matrix(camera_position, look_at, camera_up_direction):
    z_axis = (camera_position - look_at)
    z_axis = z_axis / (z_axis.norm(dim=1, keepdim=True) + 1e-10)
    if camera_up_direction.shape[0] < z_axis.shape[0]:
        camera_up_direction = camera_up_direction.repeat(z_axis.shape[0], 1)
    elif z_axis.shape[0] < camera_up_direction.shape[0]:
        z_axis = z_axis.repeat(camera_up_direction.shape[0], 1)
    x_axis = torch.cross(camera_up_direction, z_axis, dim=1)
    x_axis = x_axis / (x_axis.norm(dim=1, keepdim=True) + 1e-10)
    y_axis = torch.cross(z_axis, x_axis, dim=1)
    rot_part = torch.stack([x_axis, y_axis, z_axis], dim=2)
    trans_part = (-camera_position.unsqueeze(1) @ rot_part)
    return torch.cat([rot_part, trans_part], dim=1)


def rotate_translate_points(points, camera_rot, camera_trans):
    translated_points = points - camera_trans.view(-1, 1, 3)
    return torch.matmul(translated_points, camera_rot.permute(0, 2, 1))


# --- Pinhole intrinsics (Kaolin intrinsics_pinhole.py, simplified) ---

class PinholeIntrinsics:
    DEFAULT_NEAR = 1e-2
    DEFAULT_FAR = 1e2

    def __init__(self, width, height, focal_x, focal_y, x0, y0, near, far, device):
        self.width = int(width)
        self.height = int(height)
        self.near = float(near)
        self.far = float(far)
        self.ndc_min = -1.0
        self.ndc_max = 1.0
        self.device = torch.device(device)
        dt = torch.float32
        self.focal_x = torch.tensor([focal_x], device=self.device, dtype=dt)
        self.focal_y = torch.tensor([focal_y], device=self.device, dtype=dt)
        self.x0 = torch.tensor([x0], device=self.device, dtype=dt)
        self.y0 = torch.tensor([y0], device=self.device, dtype=dt)
        self.dtype = dt

    def __len__(self):
        return 1

    @classmethod
    def from_fov(cls, width, height, fov, device):
        tan_half = np.tan(fov / 2.0)
        focal = (height / 2.0) / tan_half
        return cls(width, height, focal, focal, 0.0, 0.0,
                   cls.DEFAULT_NEAR, cls.DEFAULT_FAR, device)

    def _perspective_matrix(self) -> torch.Tensor:
        zero = torch.zeros_like(self.focal_x)
        one = torch.ones_like(self.focal_x)
        rows = [
            torch.stack([self.focal_x, zero, -self.x0, zero], dim=-1),
            torch.stack([zero, self.focal_y, -self.y0, zero], dim=-1),
            torch.stack([zero, zero, zero, one], dim=-1),
            torch.stack([zero, zero, one, zero], dim=-1),
        ]
        return torch.stack(rows, dim=1)

    def _ndc_matrix(self, left, right, bottom, top, near, far) -> torch.Tensor:
        tx = -(right + left) / (right - left)
        ty = -(top + bottom) / (top - bottom)
        if self.ndc_min == -1 and self.ndc_max == 1:
            U = -2.0 * near * far / (far - near)
            V = -(far + near) / (far - near)
        else:
            raise NotImplementedError("NDC range must be [-1, 1] for this port.")
        ndc_mat = self.focal_x.new_tensor([
            [2.0 / (right - left), 0.0, 0.0, -tx],
            [0.0, 2.0 / (top - bottom), 0.0, -ty],
            [0.0, 0.0, U, V],
            [0.0, 0.0, 0.0, -1.0],
        ], dtype=self.dtype)
        return ndc_mat.unsqueeze(0)

    def projection_matrix(self) -> torch.Tensor:
        persp_matrix = self._perspective_matrix()
        top = self.height / 2
        bottom = -top
        right = self.width / 2
        left = -right
        ndc = self._ndc_matrix(left, right, bottom, top, self.near, self.far)
        return ndc @ persp_matrix

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        proj = self.projection_matrix()
        homogeneous_vecs = _up_to_homogeneous(vectors)
        num_cameras = len(self)
        batch_size = vectors.shape[-2]
        v = homogeneous_vecs.expand(num_cameras, batch_size, 4)[..., None]
        proj = proj[:, None].expand(num_cameras, batch_size, 4, 4)
        transformed_v = (proj @ v).squeeze(-1)
        return transformed_v

    def transform(self, vectors: torch.Tensor) -> torch.Tensor:
        transformed_v = self.project(vectors)
        return _down_from_homogeneous(transformed_v)


# --- Orthographic intrinsics (Kaolin intrinsics_ortho.py) ---

class OrthographicIntrinsics:
    DEFAULT_NEAR = 1e-2
    DEFAULT_FAR = 1e2

    def __init__(self, width, height, fov_distance, near, far, device):
        self.width = int(width)
        self.height = int(height)
        self.near = float(near)
        self.far = float(far)
        self.ndc_min = -1.0
        self.ndc_max = 1.0
        self.device = torch.device(device)
        dt = torch.float32
        self.fov_distance = torch.tensor([fov_distance], device=self.device, dtype=dt)
        self.dtype = dt

    def __len__(self):
        return 1

    @classmethod
    def from_frustum(cls, width, height, near, far, fov_distance, device):
        return cls(width, height, fov_distance, near, far, device)

    def _orthographic_matrix(self, left, right, bottom, top, near, far) -> torch.Tensor:
        zero = torch.zeros_like(self.fov_distance)
        one = torch.ones_like(self.fov_distance)
        tx = torch.full_like(self.fov_distance, -(right + left) / (right - left))
        ty = torch.full_like(self.fov_distance, -(top + bottom) / (top - bottom))
        tz = torch.full_like(self.fov_distance, -(far + near) / (far - near))
        W = right - left
        H = top - bottom
        D = torch.full_like(self.fov_distance, far - near)
        fov = self.fov_distance
        rows = [
            torch.stack([2.0 / (fov * W), zero, zero, tx], dim=-1),
            torch.stack([zero, 2.0 / (fov * H), zero, ty], dim=-1),
            torch.stack([zero, zero, -2.0 / D, tz], dim=-1),
            torch.stack([zero, zero, zero, one], dim=-1),
        ]
        return torch.stack(rows, dim=1)

    def projection_matrix(self) -> torch.Tensor:
        top = 1.0
        bottom = -top
        right = 1.0 * self.width / self.height
        left = -right
        return self._orthographic_matrix(left, right, bottom, top, self.near, self.far)

    def transform(self, vectors: torch.Tensor) -> torch.Tensor:
        proj = self.projection_matrix()
        homogeneous_vecs = _up_to_homogeneous(vectors)
        num_cameras = len(self)
        batch_size = vectors.shape[-2]
        v = homogeneous_vecs.expand(num_cameras, batch_size, 4)[..., None]
        proj = proj[:, None].expand(num_cameras, batch_size, 4, 4)
        transformed_v = (proj @ v).squeeze(-1)
        return _down_from_homogeneous(transformed_v)


# --- mesh ops (Kaolin ops.mesh) ---

def index_vertices_by_faces(vertices, faces):
    """vertices: (B, V, D), faces: (F, 3) -> (B, F, 3, D)"""
    return vertices[:, faces.long()]


def face_normals(face_vertices_camera, unit=True):
    """face_vertices_camera: (B, F, 3, 3) -> (B, F, 3)"""
    v0 = face_vertices_camera[:, :, 0, :]
    v1 = face_vertices_camera[:, :, 1, :]
    v2 = face_vertices_camera[:, :, 2, :]
    n = torch.cross(v1 - v0, v2 - v0, dim=-1)
    if unit:
        n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
    return n


# --- texture_mapping (Kaolin render/mesh/utils.py) ---

def texture_mapping(texture_coordinates, texture_maps, mode='nearest'):
    batch_size = texture_coordinates.shape[0]
    num_channels = texture_maps.shape[1]
    _texture_coordinates = texture_coordinates.reshape(batch_size, -1, 1, 2)
    _texture_coordinates = torch.clamp(_texture_coordinates, 0., 1.)
    _texture_coordinates = _texture_coordinates * 2 - 1
    _texture_coordinates[:, :, :, 1] = -_texture_coordinates[:, :, :, 1]
    texture_interpolates = F.grid_sample(
        texture_maps, _texture_coordinates, mode=mode,
        align_corners=False, padding_mode='border',
    )
    texture_interpolates = texture_interpolates.permute(0, 2, 3, 1)
    return texture_interpolates.reshape(batch_size, *texture_coordinates.shape[1:-1], num_channels)


# --- nvdiffrast path (Kaolin rasterization.py _legacy_to_opengl + _nvdiff_rasterize) ---

def _legacy_to_opengl(face_vertices_image, face_vertices_z, valid_faces=None):
    z = -face_vertices_z / (abs(face_vertices_z).max() + 1e-6)
    _face_vertices_image = face_vertices_image.reshape(*face_vertices_image.shape[:-3], -1, 2)
    pos = torch.stack([
        _face_vertices_image[..., 0],
        -_face_vertices_image[..., 1],
        z.reshape(*z.shape[:-2], -1),
    ], dim=-1)
    if valid_faces is None:
        pos = F.pad(pos, (0, 1), value=1.)
    else:
        pad = (valid_faces.unsqueeze(-1) * 2. - 1.).expand(*valid_faces.shape, 3)
        pad = pad.reshape(*valid_faces.shape[:-1], -1, 1)
        pos = torch.cat([pos, pad], dim=-1)
    tri = torch.arange(pos.shape[-2], device=pos.device, dtype=torch.int32).reshape(-1, 3)
    return pos, tri


def rasterize(height, width, face_vertices_z, face_vertices_image, face_features,
              valid_faces=None, device=None):
    """
    Kaolin-compatible rasterize using nvdiffrast.
    face_features: tensor or list/tuple of tensors (concatenated along last dim).
    Returns (outputs, face_idx) where outputs is tuple if input was list, else single tensor.
    """
    device = device or face_vertices_z.device
    glctx = _get_glctx(device)
    split_outputs = isinstance(face_features, (list, tuple))
    if split_outputs:
        _face_features = torch.cat(face_features, dim=-1)
    else:
        _face_features = face_features
    pos, tri = _legacy_to_opengl(face_vertices_image, face_vertices_z, valid_faces)
    rast = dr.rasterize(glctx, pos, tri, (int(height), int(width)), grad_db=False)
    _face_features = _face_features.reshape(
        *_face_features.shape[:-3], _face_features.shape[-3] * 3, -1)
    output = dr.interpolate(_face_features.contiguous(), rast[0], tri)
    interpolated = output[0]
    face_idx = (rast[0][..., -1].long() - 1).contiguous()
    if not split_outputs:
        return interpolated, face_idx
    outs, cur = [], 0
    for ff in face_features:
        c = ff.shape[-1]
        outs.append(interpolated[..., cur:cur + c])
        cur += c
    return tuple(outs), face_idx


def prepare_vertices(vertices, faces, intrinsics, camera_rot=None, camera_trans=None, camera_transform=None):
    if camera_transform is None:
        assert camera_rot is not None and camera_trans is not None, \
            "camera_transform or camera_trans and camera_rot must be defined"
        vertices_camera = rotate_translate_points(vertices, camera_rot, camera_trans)
    else:
        assert camera_trans is None and camera_rot is None, \
            "camera_trans and camera_rot must be None when camera_transform is defined"
        padded_vertices = F.pad(vertices, (0, 1), mode='constant', value=1.)
        vertices_camera = (padded_vertices @ camera_transform)

    vertices_image = intrinsics.transform(vertices_camera)[:, :, :2]

    face_vertices_camera = index_vertices_by_faces(vertices_camera, faces)
    face_vertices_image = index_vertices_by_faces(vertices_image, faces)
    fn = face_normals(face_vertices_camera, unit=True)
    return face_vertices_camera, face_vertices_image, fn


class Renderer:
    def __init__(self, render_cfg, mesh_face_num, device):
        self.device = device
        project_mode = render_cfg.projection_mode
        fov_para = render_cfg.fov_para
        self.render_angle_thres = render_cfg.render_angle_thres
        self.calcu_uncolored_mode = render_cfg.calcu_uncolored_mode
        self.dims = (render_cfg.grid_size, render_cfg.grid_size)
        self.look_at_height = render_cfg.look_at_height
        self.interpolation_mode = render_cfg.texture_interpolation_mode
        assert self.interpolation_mode in ['nearest', 'bilinear', 'bicubic'], \
            f'no interpolation mode: {self.interpolation_mode}'
        assert self.calcu_uncolored_mode in ['WarpGrid', 'FACE_ID', 'DIFF'], \
            f'no uncolored mask caculation mode: {self.calcu_uncolored_mode}'
        assert project_mode in ['Pinhole', 'Orthographic'], \
            f'no projecttion mode: {project_mode}'

        if project_mode == "Pinhole":
            self.intrinsics = PinholeIntrinsics.from_fov(
                width=1200, height=1200, fov=fov_para, device=device)
        else:
            self.intrinsics = OrthographicIntrinsics.from_frustum(
                width=1200, height=1200, near=-800, far=800,
                fov_distance=fov_para, device=device)
        self.mesh_face_num = mesh_face_num + 1
        self.seen_faces = torch.zeros(1, self.mesh_face_num, 1, device=self.device)

    def clear_seen_faces(self):
        self.seen_faces = torch.zeros(1, self.mesh_face_num, 1, device=self.device)

    def get_camera_from_view(self, theta, phi, radius):
        th = theta.item() if torch.is_tensor(theta) else float(theta)
        ph = phi.item() if torch.is_tensor(phi) else float(phi)
        rad = radius.item() if torch.is_tensor(radius) else float(radius)
        x = rad * np.sin(th) * np.sin(ph)
        y = rad * np.cos(th)
        z = rad * np.sin(th) * np.cos(ph)

        pos = torch.tensor([x, y, z], device=self.device, dtype=torch.float32).unsqueeze(0)
        look_at = torch.zeros_like(pos)
        look_at[:, 1] = self.look_at_height
        direction = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0)
        camera_transform = generate_transformation_matrix(pos, look_at, direction)
        return camera_transform

    def normalize_depth(self, depth_map):
        assert depth_map.max() <= 0.0, 'depth map should be negative'
        object_mask = depth_map != 0
        min_val = 0.5
        depth_map[object_mask] = ((1 - min_val) * (depth_map[object_mask] - depth_map[object_mask].min()) / (
                depth_map[object_mask].max() - depth_map[object_mask].min())) + min_val
        return depth_map

    def UV_pos_render(self, verts, faces, uv_face_attr, texture_dims):
        face_vertices_world = index_vertices_by_faces(verts.unsqueeze(0), faces)
        face_vertices_z = torch.zeros_like(face_vertices_world[:, :, :, -1], device=self.device)
        uv_position, face_idx = rasterize(
            texture_dims[0], texture_dims[1],
            face_vertices_z, uv_face_attr * 2 - 1,
            face_vertices_world, device=self.device,
        )
        uv_position = torch.clamp(uv_position, -1, 1)
        uv_position = uv_position / 2 + 0.5
        uv_position[face_idx == -1] = 0
        return uv_position

    def forward_texturing_render(self, verts, faces, uv_face_attr, theta, phi, radius,
                                 view_target, uncolored_mask, texture_dims):
        camera_transform = self.get_camera_from_view(theta, phi, radius)
        face_vertices_camera, face_vertices_image, face_normals = prepare_vertices(
            verts.to(self.device), faces.to(self.device), intrinsics=self.intrinsics,
            camera_transform=camera_transform)
        face_vertices_z = face_vertices_camera[:, :, :, -1]
        _, face_idx = rasterize(
            texture_dims[0], texture_dims[1],
            face_vertices_z, face_vertices_image,
            face_vertices_z.unsqueeze(3), device=self.device,
        )
        valid_face_idx = [int(i) for i in np.unique(face_idx.detach().cpu().numpy()) if i >= 0]
        seen_cons_from_view = torch.zeros(1, self.mesh_face_num - 1, device=self.device)
        seen_cons_from_view[:, valid_face_idx] = 1

        vertex_normals = trimesh.geometry.mean_vertex_normals(
            vertex_count=verts.size(0), faces=faces.cpu(),
            face_normals=face_normals[0].cpu(),
        )
        vertex_normals = torch.from_numpy(vertex_normals).unsqueeze(0).float().to(self.device)
        face_vertices_normals = index_vertices_by_faces(vertex_normals, faces)

        face_vertices_normal_z = face_vertices_normals[:, :, :, 2:3]
        normal_map, _ = rasterize(
            texture_dims[0], texture_dims[1], face_vertices_z,
            uv_face_attr * 2 - 1,
            face_vertices_normal_z,
            valid_faces=seen_cons_from_view.to(torch.bool),
            device=self.device,
        )
        cos_thres = np.cos(self.render_angle_thres / 180 * np.pi)
        normal_map[normal_map < cos_thres] = 0
        valid_face_mask = normal_map.clone()
        valid_face_mask[valid_face_mask > 0] = 1

        uv3d = torch.zeros_like(face_vertices_camera[:, :, :, -1], device=self.device)
        texture_h, texture_w = texture_dims[0], texture_dims[1]
        uv_features_inv, _ = rasterize(
            texture_h, texture_w, uv3d, uv_face_attr * 2 - 1,
            face_vertices_image,
            valid_faces=seen_cons_from_view.to(torch.bool),
            device=self.device,
        )
        uv_features_inv = (uv_features_inv + 1) / 2
        cur_texture_map = texture_mapping(
            uv_features_inv, view_target, mode=self.interpolation_mode)
        cur_texture_map = cur_texture_map * valid_face_mask
        cur_texture_update_area = texture_mapping(
            uv_features_inv, uncolored_mask.repeat(1, 3, 1, 1), mode=self.interpolation_mode)
        cur_texture_update_area[cur_texture_update_area > 0] = 1
        cur_texture_update_area = cur_texture_update_area * valid_face_mask

        return (cur_texture_map.permute(0, 3, 1, 2),
                cur_texture_update_area.permute(0, 3, 1, 2),
                normal_map.permute(0, 3, 1, 2))

    def render_single_view_texture(self, verts, faces, uv_face_attr, texture_map, theta, phi, radius,
                                   render_cache=None, dims=None, texture_default_color=(0.8, 0.1, 0.8)):
        dims = self.dims if dims is None else dims

        if render_cache is None:
            camera_transform = self.get_camera_from_view(theta, phi, radius)
            face_vertices_camera, face_vertices_image, face_normals = prepare_vertices(
                verts.to(self.device), faces.to(self.device), intrinsics=self.intrinsics,
                camera_transform=camera_transform)
            face_features_rasterized, face_idx = rasterize(
                dims[1], dims[0],
                face_vertices_camera[:, :, :, -1],
                face_vertices_image,
                [face_vertices_camera[:, :, :, -1:], uv_face_attr],
                device=self.device,
            )
            depth_map = self.normalize_depth(face_features_rasterized[0])
            uv_features = face_features_rasterized[1].detach()
        else:
            face_normals = render_cache['face_normals']
            uv_features = render_cache['uv_features']
            face_idx = render_cache['face_idx']
            depth_map = render_cache['depth_map']

        mask = (face_idx > -1).float()[..., None]
        image_features = texture_mapping(uv_features, texture_map, mode=self.interpolation_mode)
        uncolored_mask = None

        if render_cache is None:
            tc = torch.tensor(texture_default_color, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            if self.calcu_uncolored_mode == "WarpGrid":
                texture_map_diff = (texture_map.detach() - tc).abs().sum(axis=1)
                uncolored_texture_map = (texture_map_diff < 0.1).float().unsqueeze(0)
                uncolored_mask = texture_mapping(uv_features, uncolored_texture_map,
                                                 mode=self.interpolation_mode)
            elif self.calcu_uncolored_mode == "FACE_ID":
                check = (face_idx > -1) & (face_idx < self.mesh_face_num - 1)
                cur_seen_faces = torch.zeros(1, self.mesh_face_num, 1, device=self.device)
                cur_seen_faces[:, face_idx[check].view(-1)] = 1.0
                cur_seen_faces = ((cur_seen_faces - self.seen_faces) > 0).float()
                uncolored_mask = cur_seen_faces[0][face_idx, :]
                self.seen_faces = ((cur_seen_faces + self.seen_faces) > 0).float()
            elif self.calcu_uncolored_mode == "DIFF":
                diff = (image_features.permute(0, 3, 1, 2).clamp(0, 1).detach() - tc).abs().sum(axis=1)
                uncolored_mask = (diff < 0.1).float().unsqueeze(-1).clamp(0, 1).detach()
            uncolored_mask = (uncolored_mask * mask + 0 * (1 - mask)).permute(0, 3, 1, 2)

        image_features = image_features * mask + 1 * (1 - mask)
        normals_image = face_normals[0][face_idx, :]

        render_cache = dict(uv_features=uv_features, face_normals=face_normals,
                            face_idx=face_idx, depth_map=depth_map)
        return (image_features.permute(0, 3, 1, 2), depth_map.permute(0, 3, 1, 2),
                mask.permute(0, 3, 1, 2), uncolored_mask, normals_image.permute(0, 3, 1, 2),
                render_cache)