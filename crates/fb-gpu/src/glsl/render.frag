#version 450
layout(location = 0) in vec4 i_color;
layout(location = 1) in vec2 i_world;
layout(location = 2) in vec2 i_center;
layout(location = 3) in float i_radius;
layout(location = 0) out vec4 frag;
void main() {
    if (i_radius <= 0.0) {
        frag = i_color; // flat geometry (background gradient, floor)
    } else {
        // analytic anti-aliased disc: a sprite shaded by the fragment shader
        float d = distance(i_world, i_center);
        float aa = max(fwidth(d), 1.0);
        float cov = clamp((i_radius - d) / aa + 0.5, 0.0, 1.0);
        if (cov <= 0.0) { discard; }
        vec2 n = (i_center - i_world) / max(i_radius, 1.0);
        float lit = clamp(dot(normalize(vec2(-0.5, -0.7)), n) * 0.5 + 0.6, 0.0, 1.0);
        frag = vec4(i_color.rgb * (0.35 + 0.65 * lit), i_color.a * cov);
    }
}
