#version 450
// Hardware render pipeline (graphics plane), vertex stage: vertex-pulled from the arena.
// One GVertex is 48 bytes; must match render.metal and workloads' gravity.rs.
struct GVertex { vec4 color; vec2 pos; vec2 center; float radius; float p0; float p1; float p2; };
layout(std430, set = 0, binding = 0) readonly buffer V { GVertex verts[]; };
layout(push_constant) uniform U { vec2 viewport; } u;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec2 o_world;
layout(location = 2) out vec2 o_center;
layout(location = 3) out float o_radius;
void main() {
    GVertex g = verts[gl_VertexIndex];
    // pixel space (y down) -> Vulkan NDC (y down as well)
    vec2 ndc = vec2(g.pos.x / u.viewport.x * 2.0 - 1.0, g.pos.y / u.viewport.y * 2.0 - 1.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    o_color = g.color;
    o_world = g.pos;
    o_center = g.center;
    o_radius = g.radius;
}
