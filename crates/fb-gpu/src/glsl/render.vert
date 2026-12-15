#version 450
// Hardware render pipeline (graphics plane), vertex stage. Vertices are read from the
// arena through the vertex-input path: one 48-byte GVertex per vertex (must match
// render.metal and workloads' gravity.rs):
//   vec4 color @0, vec2 pos @16, vec2 center @24, float radius @32, 3 floats padding.
layout(location = 0) in vec4 a_color;
layout(location = 1) in vec2 a_pos;
layout(location = 2) in vec2 a_center;
layout(location = 3) in float a_radius;
// ysign: -1 on drivers that rasterize clip space upside down (fb-gpu measures it once).
layout(push_constant) uniform U { vec2 viewport; float ysign; float pad; } u;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec2 o_world;
layout(location = 2) out vec2 o_center;
layout(location = 3) out float o_radius;
void main() {
    // pixel space (y down) -> Vulkan NDC (y down as well)
    vec2 ndc = vec2(a_pos.x / u.viewport.x * 2.0 - 1.0, (a_pos.y / u.viewport.y * 2.0 - 1.0) * u.ysign);
    gl_Position = vec4(ndc, 0.0, 1.0);
    o_color = a_color;
    o_world = a_pos;
    o_center = a_center;
    o_radius = a_radius;
}
