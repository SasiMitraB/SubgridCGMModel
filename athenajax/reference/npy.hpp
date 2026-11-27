// Minimal .npy reader/writer (little-endian, C order) for the AthenaJAX reference programs.
#ifndef ATHENAJAX_REFERENCE_NPY_HPP_
#define ATHENAJAX_REFERENCE_NPY_HPP_

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace npy {

template <typename T> inline const char *descr();
template <> inline const char *descr<double>() { return "<f8"; }
template <> inline const char *descr<float>() { return "<f4"; }
template <> inline const char *descr<int32_t>() { return "<i4"; }
template <> inline const char *descr<int64_t>() { return "<i8"; }

[[noreturn]] inline void fail(const std::string &msg) {
  std::fprintf(stderr, "npy: %s\n", msg.c_str());
  std::exit(1);
}

template <typename T>
void save(const std::string &path, const T *data, const std::vector<int64_t> &shape) {
  std::string dict = std::string("{'descr': '") + descr<T>() +
                     "', 'fortran_order': False, 'shape': (";
  for (size_t d = 0; d < shape.size(); ++d) {
    dict += std::to_string(shape[d]);
    if (shape.size() == 1 || d + 1 < shape.size()) dict += ",";
    if (d + 1 < shape.size()) dict += " ";
  }
  dict += "), }";
  // pad so that magic(6)+version(2)+len(2)+dict+'\n' is a multiple of 64
  size_t total = 10 + dict.size() + 1;
  dict += std::string((64 - total % 64) % 64, ' ');
  dict += "\n";
  FILE *f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) fail("cannot write " + path);
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  std::fwrite(magic, 1, 8, f);
  uint16_t hlen = static_cast<uint16_t>(dict.size());
  std::fwrite(&hlen, 2, 1, f);
  std::fwrite(dict.data(), 1, dict.size(), f);
  int64_t n = 1;
  for (auto s : shape) n *= s;
  std::fwrite(data, sizeof(T), n, f);
  std::fclose(f);
}

// Loads an array whose dtype must be T. Returns the data, fills shape.
template <typename T>
std::vector<T> load(const std::string &path, std::vector<int64_t> &shape) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) fail("cannot read " + path);
  char magic[8];
  if (std::fread(magic, 1, 8, f) != 8 || magic[1] != 'N') fail("bad magic in " + path);
  uint32_t hlen = 0;
  if (magic[6] == 1) {
    uint16_t h16;
    if (std::fread(&h16, 2, 1, f) != 1) fail("bad header in " + path);
    hlen = h16;
  } else {
    if (std::fread(&hlen, 4, 1, f) != 1) fail("bad header in " + path);
  }
  std::string dict(hlen, ' ');
  if (std::fread(&dict[0], 1, hlen, f) != hlen) fail("bad header in " + path);
  if (dict.find(descr<T>()) == std::string::npos) fail("wrong dtype in " + path);
  if (dict.find("'fortran_order': False") == std::string::npos) fail("not C order: " + path);
  size_t p = dict.find("'shape': (") + 10, q = dict.find(")", p);
  std::string s = dict.substr(p, q - p);
  shape.clear();
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(",", pos);
    std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (tok.find_first_not_of(" ") != std::string::npos) shape.push_back(std::stoll(tok));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  int64_t n = 1;
  for (auto d : shape) n *= d;
  std::vector<T> data(n);
  if (static_cast<int64_t>(std::fread(data.data(), sizeof(T), n, f)) != n)
    fail("short read in " + path);
  std::fclose(f);
  return data;
}

}  // namespace npy
#endif  // ATHENAJAX_REFERENCE_NPY_HPP_
