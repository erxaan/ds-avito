#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#include <array>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
using Key = uint32_t;
using Ids = vector<Key>;
constexpr int DIM = 48;
constexpr int MAXTOK = 32;
inline Key hashword(Key h, const string &w) {
  for (unsigned char c : w)
    h = (h ^ c) * 16777619u;
  return h;
}
string root(string w) {
  if (number(w) || w.size() < 6)
    return w;
  for (string f :
       {"ami", "yah", "aya", "uyu", "ogo", "omu", "ie", "ii", "oi", "oe",
        "ye",  "yh",  "ah",  "ov",  "om",  "yi",  "a",  "i",  "y",  "u"})
    if (w.size() >= 4 + f.size() &&
        w.compare(w.size() - f.size(), f.size(), f) == 0) {
      w.resize(w.size() - f.size());
      break;
    }
  return w;
}
Ids tokens(const string &x) {
  auto t = parse(x);
  Ids ids;
  auto put = [&](Key key) {
    if (ids.size() < MAXTOK && find(ids.begin(), ids.end(), key) == ids.end())
      ids.push_back(key);
  };
  vector<string> ws;
  for (auto &w : t.words) {
    if (w.empty() || (w.size() == 1 && !number(w) &&
                      string("vakios").find(w) != string::npos))
      continue;
    auto b = root(w);
    ws.push_back(b);
    put(hashword(1, b));
  }
  for (int i = 1; i < int(ws.size()); i++)
    put(hashword(2, ws[i - 1] + "~" + ws[i]));
  for (const auto &w : ws) {
    if (w.size() < 4 || number(w))
      continue;
    put(hashword(3, w.substr(0, 4)));
    for (int j = 1; j + 4 <= int(w.size()); j += 2)
      put(hashword(4, w.substr(j, 4)));
  }
  if (ids.empty())
    ids.push_back(0);
  return ids;
}
#ifdef COMPILE_CODEC
int main() {
  ifstream f("words.txt");
  vector<Ids> docs;
  vector<int> sizes;
  unordered_map<Key, int> counts;
  for (int k = 0; k < 2; k++) {
    string line;
    getline(f, line);
    int n = stoi(line);
    sizes.push_back(n);
    for (int i = 0; i < n; ++i) {
      getline(f, line);
      docs.push_back(tokens(line));
      for (auto v : docs.back())
        counts[v]++;
    }
  }
  // нумерация по первому появлению токена
  unordered_map<Key, int> vocab;
  vector<int> idx{0}, keys;
  vector<float> weights;
  for (auto &r : docs) {
    float sum = 0;
    int b = keys.size();
    for (auto v : r) {
      int ct = counts[v];
      if (ct < 5)
        continue;
      int id = vocab.emplace(v, 1 + vocab.size()).first->second;
      keys.push_back(id);
      float z = pow(log(1 + 1400000.f / (20 + ct)), .28f);
      weights.push_back(z);
      sum += z * z;
    }
    if (b == int(keys.size())) {
      keys.push_back(0);
      weights.push_back(1);
      sum = 1;
    }
    for (int j = b; j < int(keys.size()); ++j)
      weights[j] /= sqrt(sum);
    idx.push_back(keys.size());
  }
  cerr << sizes[0] << " queries, " << sizes[1] << " titles, " << vocab.size()
       << " units, " << keys.size() << " occurrences" << endl;
  ofstream o("bags.bin", ios::binary);
  sizes.push_back(vocab.size() + 1);
  sizes.push_back(keys.size());
  o.write((char *)sizes.data(), 16);
  o.write((char *)idx.data(), idx.size() * 4);
  o.write((char *)keys.data(), keys.size() * 4);
  o.write((char *)weights.data(), weights.size() * 4);
  return o ? 0 : 1;
}
#else
extern "C" void project(int n, const int *samples, const int *idx,
                        const int *keys, const float *w, const float *emb,
                        float *z) {
  for (int i = 0; i < n; i++) {
    float *row = z + i * DIM;
    fill_n(row, DIM, 0.f);
    for (int k = idx[samples[i]]; k < idx[samples[i] + 1]; k++) {
      const float *e = emb + DIM * keys[k];
      float a = w[k];
      for (int d = 0; d < DIM; d++)
        row[d] += e[d] * a;
    }
  }
}
extern "C" void update(int n, const int *samples, const int *idx,
                       const int *keys, const float *w, float *emb,
                       const float *g, float *acc, float lr) {
  for (int i = 0; i < n; i++) {
    const float *row = g + i * DIM;
    float norm = 0;
    for (int d = 0; d < DIM; d++)
      norm += row[d] * row[d];
    for (int k = idx[samples[i]]; k < idx[samples[i] + 1]; k++) {
      float *e = emb + DIM * keys[k];
      float a = w[k];
      float eta = lr * a / sqrt(acc[keys[k]] += a * a * norm);
      for (int d = 0; d < DIM; d++)
        e[d] -= eta * row[d];
    }
  }
}
#endif
