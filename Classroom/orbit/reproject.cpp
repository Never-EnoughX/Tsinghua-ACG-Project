// Depth-tested view synthesis on the actual triangle meshes of the entry frame.
// camera.py supplies normalized camera matrices. The thirteen Cycles keys are
// samples of appearance only. Every frame gets a fresh visibility buffer.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>
using namespace std;
// camera.py writes the vessel first, the studio second, then five character
// meshes.
constexpr int STUDIO = 1, FIRST_CHARACTER = 2, AFTER_CHARACTER = 7;
std::atomic<bool> write_failed{false};
const int W = 1152, H = 648, N = W * H;
using byte3 = array<unsigned char, 3>;
struct V {
  float x, y, z;
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator*(float v) const { return {x * v, y * v, z * v}; }
  V operator-(V b) const { return (*this) + (b * (-1)); }
};
float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
struct Row {
  V m;
  float w;
  float eval(V p) const { return dot(p, m) + w; }
};
struct Camera {
  Row a, b, c;
  V project(V p) const {
    float d = c.eval(p);
    if (d <= 1e-6f) return {0, 0, -1};
    return {a.eval(p) * W / d - .5f, b.eval(p) * H / d - .5f, 1 / d};
  }
} cams[181];
struct F {
  int a, b, c;
};
struct Shape {
  vector<V> v;
  vector<F> f;
};
vector<Shape> scene;
struct Z {
  float inv = 0;
  int obj = -1;
};
struct Image {
  vector<Z> z;
  vector<float> safe;
  vector<byte3> rgb;
};
Image maps[13];
// Barycentric interpolation of reciprocal depth keeps the nearest triangle.
void raster(int frame, vector<Z>& buf) {
  buf.resize(N);
  for (int j = 0; j < (int)scene.size(); j++) {
    auto& mesh = scene[j];
    vector<V> pts(mesh.v.size());
    for (size_t k = 0; k < pts.size(); k++)
      pts[k] = cams[frame].project(mesh.v[k]);
    for (auto f : mesh.f) {
      auto a = pts[f.a], b = pts[f.b], c = pts[f.c];
      if (!(a.z > 0 && b.z > 0 && c.z > 0)) continue;
      int x0 = max(0, (int)ceilf(min({a.x, b.x, c.x}))),
          x1 = min(W - 1, (int)floorf(max({a.x, b.x, c.x})));
      int y0 = max(0, (int)ceilf(min({a.y, b.y, c.y}))),
          y1 = min(H - 1, (int)floorf(max({a.y, b.y, c.y})));
      if (x0 > x1 || y0 > y1) continue;
      V u = b - a, v = c - a;
      float d = u.x * v.y - v.x * u.y;
      if (fabsf(d) < 1e-7f) continue;
      float ix = v.y / d, iy = -v.x / d, jx = -u.y / d, jy = u.x / d;
      for (int y = y0; y <= y1; y++) {
        float l0 = iy * (y - a.y), m0 = jy * (y - a.y);
        for (int x = x0; x <= x1; x++) {
          float l = (x - a.x) * ix + l0, m = (x - a.x) * jx + m0;
          if (l < -.00005f || m < -.00005f || l + m > 1.00005f) continue;
          float q = a.z + l * u.z + m * v.z;
          Z& z = buf[y * W + x];
          if (q > z.inv) z = {q, j};
        }
      }
    }
  }
}

float sat(float x) { return min(1.f, max(0.f, x)); }
int cl(int v, int n) { return max(0, min(n - 1, v)); }

constexpr int S = 145;
V grid[S * S];
float countMap[S * S];
// Accumulate the diffuse studio floor in world coordinates from visible
// samples.
void bakeRoom() {
  for (int k = 0; k < 13; k++) {
    auto cam = cams[15 * k];
    V a = cam.a.m, b = cam.b.m, c = cam.c.m;
    float det = dot(a, cross(b, c));
    V r = cross(b, c) * (1 / det), u = cross(c, a) * (1 / det),
      w = cross(a, b) * (1 / det);
    V org = r * (-cam.a.w) + u * (-cam.b.w) + w * (-cam.c.w);
    for (int y = 4; y < H - 4; y += 2)
      for (int x = 4; x < W - 4; x += 2) {
        int pos = x + W * y;
        auto z = maps[k].z[pos];
        if (z.obj != STUDIO || !maps[k].safe[pos] || z.inv <= 0) continue;
        auto rgb = maps[k].rgb[pos];
        if (rgb[2] < 144 || rgb[0] > rgb[1]) continue;
        V P =
            org + (r * ((x + .5f) / W) + u * ((y + .5f) / H) + w) * (1 / z.inv);
        int a = cl(int(P.x * 6 + 72.5f), S), b = cl(int(P.y * 6 + 72.5f), S);
        grid[b * S + a] =
            grid[b * S + a] + V{float(rgb[0]), float(rgb[1]), float(rgb[2])};
        countMap[b * S + a] += 1;
      }
  }
  for (int i = 0; i < S * S; i++)
    if (countMap[i]) {
      grid[i] = grid[i] * (1.f / countMap[i]);
      countMap[i] = 1;
    }
  for (int iter = 0; iter < 40; iter++) {
    V buf[S * S];
    float bwt[S * S];
    for (int i = 0; i < S * S; i++) {
      V x = grid[i] * 2;
      float sum = countMap[i] * 2;
      for (int j : {i - S, i + S, i - 1, i + 1})
        if (j >= 0 && j < S * S && abs(j % S - i % S) <= 1) {
          x = x + grid[j];
          sum += countMap[j];
        }
      bwt[i] = sum > 0 ? 1 : 0;
      buf[i] = x * (1 / max(1.f, sum));
    }
    for (int i = 0; i < S * S; i++)
      if (iter < 3 || countMap[i] == 0 || iter >= 36) {
        grid[i] = buf[i];
        countMap[i] = bwt[i];
      }
  }
}
V room(V p) {
  float x = min(143.99f, max(0.f, 72 + p.x * 6)),
        y = min(143.99f, max(0.f, 72 + p.y * 6));
  int i = int(x) + S * int(y);
  x -= int(x);
  y -= int(y);
  return (grid[i] * (1 - x) + grid[i + 1] * x) * (1 - y) +
         (grid[i + S] * (1 - x) + grid[i + S + 1] * x) * y;
}
// Reproject the visible world point into nearby lighting keys. Reject samples
// belonging to another object or substantially farther from the camera.
void render(int frame) {
  char name[128];
  sprintf(name, "orbit-output/f%03d.rgb", frame);
  vector<byte3> out(N);
  if (frame == 180 || frame == 0) {
    out = maps[frame / 15].rgb;
  } else {
    vector<Z> buf;
    raster(frame, buf);
    auto cam = cams[frame];
    V a = cam.a.m, b = cam.b.m, c = cam.c.m;
    float det = dot(a, cross(b, c));
    V r = cross(b, c) * (1 / det), u = cross(c, a) * (1 / det),
      w = cross(a, b) * (1 / det);
    V org = r * (-cam.a.w) + u * (-cam.b.w) + w * (-cam.c.w);
    float kf = frame / 15.f;
    int order[13];
    for (int j = 0; j < 13; j++) order[j] = j;
    sort(order, order + 13,
         [&](int j, int k) { return abs(j - kf) < abs(k - kf); });
    float wt[13];
    for (int i = 0; i < 13; i++) {
      float q = abs(kf - i);
      wt[i] = (q <= 1 ? (.5f + .5f * cosf(q * 3.14159265f)) : .0f) +
              .004f / (.01f + q * q);
    }
    for (int y = 0; y < H; y++) {
      V ray = u * ((y + .5f) / H) + w;
      for (int x = 0; x < W; x++) {
        int id = y * W + x;
        auto z = buf[id];
        V dir = r * ((x + .5f) / W) + ray;
        float d = z.inv > 0 ? 1 / z.inv : (-2.27f - org.z) / dir.z;
        V P = org + dir * d;
        V col{};
        float sum = 0;
        if (z.obj == STUDIO || z.obj < 0) {
          V col = room(P);
          if (frame < 12) {
            float fac = sat(frame / 12.f);
            auto r = maps[0].rgb[id];
            if (maps[0].z[id].obj == STUDIO && maps[0].safe[id])
              col = col * fac +
                    V{float(r[0]), float(r[1]), float(r[2])} * (1 - fac);
          }
          if (col.y < 32) col = {127, 181, 197};
          out[id] = {(unsigned char)(col.x + .5f), (unsigned char)(col.y + .5f),
                     (unsigned char)(col.z + .5f)};
          continue;
        }
        for (int h = 0; h < 13; h++) {
          if (h >= 3 && sum > .003f) break;
          int q = order[h];
          auto& m = maps[q];
          V pj = cams[15 * q].project(P);
          if (pj.x < 0 || pj.y < 0 || pj.x >= W - 1 || pj.y >= H - 1 ||
              pj.z <= 0)
            continue;
          int X = int(pj.x), Y = int(pj.y), base = Y * W + X;
          float fx = pj.x - X, fy = pj.y - Y;
          float near = wt[q] * sat(min(min(pj.x, W - 1 - pj.x),
                                       min(pj.y, H - 1 - pj.y)) *
                                   .025f);
          for (int j = 0; j < 4; j++) {
            int p = base + (j & 1) + (j >> 1) * W;
            auto vis = m.z[p];
            if (vis.obj != z.obj || m.safe[p] == 0) continue;
            float delta = fabsf(vis.inv - pj.z) / pj.z;
            float gate = sat(1.25f - 32.f * delta);
            float ww =
                near * (j & 1 ? fx : 1 - fx) * (j & 2 ? fy : 1 - fy) * gate;
            auto rgb = m.rgb[p];
            col = col + V{float(rgb[0]), float(rgb[1]), float(rgb[2])} * ww;
            sum += ww;
          }
        }
        if (sum > .0000005f) {
          col = col * (1.f / sum);
          out[id] = {(unsigned char)(col.x + .5f), (unsigned char)(col.y + .5f),
                     (unsigned char)(col.z + .5f)};
        }
      }
    }
    // Extend a visible sample only within the same geometric object at
    // disocclusions.
    for (int pass = 0; pass < 3; pass++)
      for (int k = 0; k < N; k++) {
        int j = pass ? N - 1 - k : k;
        if (out[j][1]) continue;
        for (int v : {j - W, j + W, j - 1, j + 1, j - W - 1, j + W + 1}) {
          if (v >= 0 && v < N && abs(v % W - j % W) <= 1 && out[v][1] &&
              buf[j].obj == buf[v].obj) {
            out[j] = out[v];
            break;
          }
        }
      }
    for (int k = 0; k < N; k++)
      if (!out[k][1]) {
        for (int v : {k - 1, k + 1, k - W, k + W})
          if (v >= 0 && v < N && abs(v % W - k % W) <= 1 && out[v][1]) {
            out[k] = out[v];
            break;
          }
        if (!out[k][1]) out[k] = {110, 168, 182};
      }
  }
  ofstream file(name, ios::binary);
  file.write(reinterpret_cast<const char*>(out.data()), 3 * N);
  file.close();
  if (!file) write_failed = true;
}

static_assert(sizeof(Camera) == 48 && sizeof(V) == 12 && sizeof(F) == 12 &&
              sizeof(byte3) == 3);

template <typename T>
void read_exact(ifstream& file, T* data, size_t n) {
  if (!file.read(reinterpret_cast<char*>(data), sizeof(T) * n))
    throw runtime_error("Missing or truncated camera, mesh or RGB input");
}

void read_inputs() {
  ifstream matrices("mat.dat", ios::binary), geometry("geo.dat", ios::binary),
      views("views.dat", ios::binary);
  read_exact(matrices, cams, 181);
  while (geometry.peek() != EOF) {
    int nv, nf;
    read_exact(geometry, &nv, 1);
    read_exact(geometry, &nf, 1);
    if (nv <= 0 || nf <= 0 || nv > 5000000 || nf > 10000000)
      throw runtime_error("Invalid triangle mesh header");
    Shape mesh;
    mesh.v.resize(nv);
    mesh.f.resize(nf);
    read_exact(geometry, mesh.v.data(), nv);
    read_exact(geometry, mesh.f.data(), nf);
    for (auto face : mesh.f)
      if (min({face.a, face.b, face.c}) < 0 ||
          max({face.a, face.b, face.c}) >= nv)
        throw runtime_error("Bad triangle index");
    scene.push_back(std::move(mesh));
  }
  if (scene.size() < AFTER_CHARACTER)
    throw runtime_error("Incomplete mesh collection");
  for (auto& image : maps) {
    image.rgb.resize(N);
    read_exact(views, image.rgb.data(), N);
  }
}

int main() try {
  read_inputs();
// Suppress foreground bleeding near object silhouettes in oblique key views.
#pragma omp parallel for num_threads(7)
  for (int k = 0; k < 13; k++) {
    auto& m = maps[k];
    raster(k * 15, m.z);
    m.safe.resize(N, 1);
    for (int y = 4; y < H - 4; y++)
      for (int x = 4; x < W - 4; x++) {
        int p = y * W + x;
        auto c = m.z[p];
        if (c.obj >= FIRST_CHARACTER && c.obj < AFTER_CHARACTER) continue;
        for (int dy = -4; dy <= 4; dy++)
          for (int dx = -4; dx <= 4; dx++) {
            auto d = m.z[p + dy * W + dx];
            if (d.obj >= FIRST_CHARACTER && d.obj < AFTER_CHARACTER &&
                d.inv > c.inv * 1.02f)
              m.safe[p] = 0;
            if (d.obj != c.obj && d.inv > c.inv * 1.026f && abs(dx) <= 2 &&
                abs(dy) <= 2)
              m.safe[p] = 0;
          }
      }
  }
  bakeRoom();
#pragma omp parallel for schedule(dynamic) num_threads(8)
  for (int k = 0; k <= 180; k++) render(k);
  if (write_failed) throw runtime_error("Writing orbit-output failed");
  puts("181 calibrated mesh renders");
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}