// Shared point vertex shader for the display pass and the GPU picking pass.
// Picking renders aIndex encoded RGB into an off-screen target and reads one
// pixel back — O(1) CPU work regardless of point count.

export const POINTS_VERTEX = /* glsl */`
attribute vec3 aColor;
attribute float aSegment;
attribute float aCollision;
attribute float aProgress;
attribute float aIndex;
uniform float uSize;
uniform float uOpacity;
uniform float uSelectedSegment;
uniform float uHoverSegment;
uniform float uHighlightCollision;
uniform float uPixelScale;
varying vec3 vColor;
varying float vAlpha;
varying float vIndex;
void main() {
  vColor = aColor;
  vIndex = aIndex;
  float dim = 1.0;
  if (uSelectedSegment > -0.5) {
    if (abs(aSegment - uSelectedSegment) > 0.5) dim *= 0.14;
  } else if (uHoverSegment > -0.5) {
    if (abs(aSegment - uHoverSegment) > 0.5) dim *= 0.6;
  }
  if (uHighlightCollision > -0.5 && abs(aCollision - uHighlightCollision) > 0.5) dim *= 0.07;
  vAlpha = uOpacity * dim;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float ps = uSize * uPixelScale * (170.0 / max(1.0, -mv.z));
  gl_PointSize = clamp(ps, 1.0, 30.0 * uPixelScale);
  gl_Position = projectionMatrix * mv;
}
`;

export const POINTS_FRAGMENT = /* glsl */`
varying vec3 vColor;
varying float vAlpha;
varying float vIndex;
void main() {
  vec2 uv = gl_PointCoord - 0.5;
  if (dot(uv, uv) > 0.25) discard;
  if (vAlpha < 0.012) discard;
  gl_FragColor = vec4(vColor, vAlpha);
  #include <colorspace_fragment>
}
`;

export const PICK_FRAGMENT = /* glsl */`
varying vec3 vColor;
varying float vAlpha;
varying float vIndex;
void main() {
  float idx = vIndex + 1.0;
  vec3 col = vec3(
    mod(idx, 256.0) / 255.0,
    mod(floor(idx / 256.0), 256.0) / 255.0,
    mod(floor(idx / 65536.0), 256.0) / 255.0);
  gl_FragColor = vec4(col, 1.0);
}
`;

export function pointUniforms() {
  return {
    uSize: { value: 16.0 },
    uOpacity: { value: 0.9 },
    uSelectedSegment: { value: -1.0 },
    uHoverSegment: { value: -1.0 },
    uHighlightCollision: { value: -1.0 },
    uPixelScale: { value: 1.0 },
  };
}
