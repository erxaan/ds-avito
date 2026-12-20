#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
using namespace std;
struct Row {
  int search, q, t;
};
using Word = string;
struct Text {
  vector<Word> words;
  string flat;
  vector<int> tri;
  int len = 0, caps = 0, digits = 0, lat = 0, marks = 0, nums = 0;
};
const string letters[] = {"a",  "b",   "v", "g", "d", "e", "zh", "z",
                          "i",  "i",   "k", "l", "m", "n", "o",  "p",
                          "r",  "s",   "t", "u", "f", "h", "ts", "ch",
                          "sh", "sch", "",  "y", "",  "e", "yu", "ya"};
const unordered_map<string, string> synonyms = {{"aifon", "iphone"},
                                                {"ayfon", "iphone"},
                                                {"ifon", "iphone"},
                                                {"iphon", "iphone"},
                                                {"eppl", "apple"},
                                                {"epl", "apple"},
                                                {"samsung", "samsung"},
                                                {"syaomi", "xiaomi"},
                                                {"ksiomi", "xiaomi"},
                                                {"ksiaomi", "xiaomi"},
                                                {"huavei", "huawei"},
                                                {"honor", "honor"},
                                                {"pleisteishn", "ps"},
                                                {"pleisteishen", "ps"},
                                                {"pleisteishin", "ps"},
                                                {"plaisteishn", "ps"},
                                                {"playstation", "ps"},
                                                {"soni", "sony"},
                                                {"ps", "ps"},
                                                {"iksboks", "xbox"},
                                                {"hboks", "xbox"},
                                                {"iksbox", "xbox"},
                                                {"seriya", "series"},
                                                {"maks", "max"},
                                                {"pro", "pro"},
                                                {"palas", "plus"},
                                                {"plyus", "plus"},
                                                {"gb", "gb"},
                                                {"tb", "tb"},
                                                {"noutbuk", "laptop"},
                                                {"pk", "kompyuter"},
                                                {"bmv", "bmw"},
                                                {"mersedes", "mercedes"},
                                                {"folksvagen", "volkswagen"},
                                                {"vaz", "lada"},
                                                {"hundai", "hyundai"},
                                                {"hendai", "hyundai"},
                                                {"toiota", "toyota"},
                                                {"nissan", "nissan"},
                                                {"ford", "ford"},
                                                {"reno", "renault"},
                                                {"mazda", "mazda"},
                                                {"shevrole", "chevrolet"},
                                                {"mitsubisi", "mitsubishi"},
                                                {"shkoda", "skoda"},
                                                {"volvo", "volvo"},
                                                {"audi", "audi"},
                                                {"kia", "kia"},
                                                {"naik", "nike"},
                                                {"adidas", "adidas"},
                                                {"nyu", "new"},
                                                {"balans", "balance"},
                                                {"r", "r"},
                                                {"sm", "cm"}};
bool number(const string &x) {
  return !x.empty() && x[0] >= '0' && x[0] <= '9';
}
void flushword(Text &t, string &w) {
  if (w.empty())
    return;
  if (number(w))
    t.nums++;
  auto it = synonyms.find(w);
  if (it != synonyms.end())
    w = it->second;
  t.words.push_back(w);
  t.flat += w;
  w.clear();
}
Text parse(const string &src) {
  Text t;
  t.flat.reserve(75);
  t.words.reserve(10);
  string w;
  bool prevnum = false;
  for (size_t i = 0; i < src.size();) {
    int c = (unsigned char)src[i++];
    if (c >= 192 && c < 224 && i < src.size())
      c = ((c & 31) << 6) | (src[i++] & 63);
    else if (c >= 224) {
      while (i < src.size() && (src[i] & 192) == 128)
        i++;
      c = 32;
    }
    t.len++;
    if ((c >= 'A' && c <= 'Z') || (c >= 1040 && c <= 1071)) {
      t.caps++;
      c += 32;
    }
    if (c == 1105 || c == 1025)
      c = 1077;
    bool digit = c >= '0' && c <= '9';
    if (prevnum != digit)
      flushword(t, w);
    prevnum = digit;
    if (digit) {
      w += (char)c;
      t.digits++;
    } else if (c >= 'a' && c <= 'z') {
      t.lat++;
      w += (char)c;
    } else if (c >= 1072 && c <= 1103)
      w += letters[c - 1072];
    else {
      if (c != 32)
        t.marks++;
      flushword(t, w);
    }
  }
  flushword(t, w);
  const auto &z = t.flat;
  for (int i = 2; i < (int)z.size(); i++)
    t.tri.push_back((z[i - 2] << 16) + (z[i - 1] << 8) + z[i]);
  sort(t.tri.begin(), t.tri.end());
  return t;
}
float simword(const string &a, const string &b) {
  if (a == b)
    return 1;
  if (number(a) || number(b))
    return 0;
  int n = min(a.size(), b.size()), m = max(a.size(), b.size());
  if (n < 3)
    return 0;
  int i = 0;
  while (i < n && a[i] == b[i])
    i++;
  if (i >= 3 && i >= n - 2)
    return min(.99f, float(2 * i + 1) / (n + m));
  if (i >= 3)
    return float(2 * i) / (n + m);
  return 0;
}
int intersection(const vector<int> &a, const vector<int> &b) {
  int i = 0, j = 0, m = 0;
  while (i < (int)a.size() && j < (int)b.size()) {
    if (a[i] == b[j]) {
      i++;
      j++;
      m++;
    } else if (a[i] < b[j])
      i++;
    else
      j++;
  }
  return m;
}
int common(const string &a, const string &b) {
  int best = 0;
  for (int i = 0; i + best < (int)a.size(); i++) {
    auto j = b.find(a[i], 0);
    while (j != string::npos && j + best < b.size()) {
      int k = 1;
      while (i + k < (int)a.size() && j + k < b.size() && a[i + k] == b[j + k])
        k++;
      best = max(k, best);
      j = b.find(a[i], j + 1);
    }
  }
  return best;
}
const string names =
    "qlen qtokens qnums tlen ttokens tnums tdigits tupper tlatin tmarks "
    "tlatshare tdigitshare qteq qins tinquery qprefix wcover wprecision "
    "wlenmatch wsoft wsoftmin wsoftlast wsoftfirst nummatch numfrac numwrong "
    "trirecall triprecision trif1 longestpart commonlen firstpos qrare "
    "title_common title_popular title_overlap samefirst samebegin sameend "
    "isnew isused isbad ispromo";
vector<string> getwords(ifstream &f) {
  string l;
  getline(f, l);
  int n = stoi(l);
  vector<string> v(n);
  for (auto &u : v)
    getline(f, u);
  return v;
}
inline bool has(const string &w, const char *s) {
  return w.find(s) != string::npos;
}
#ifndef ONLY_TEXT_HELPERS
int main(int argc, char **argv) {
  ifstream words("words.txt");
  auto Q = getwords(words), T = getwords(words);
  ifstream f("tokens.bin", ios::binary | ios::ate);
  size_t n = f.tellg() / sizeof(Row);
  vector<Row> all(n);
  f.seekg(0);
  f.read((char *)all.data(), n * sizeof(Row));
  ifstream k("keep.npy", ios::binary | ios::ate);
  size_t m = stoull(argv[1]);
  vector<int64_t> keep(m);
  k.seekg(-int64_t(m * 8), ios::end);
  k.read((char *)keep.data(), m * 8);
  vector<int> starts;
  for (int i = 0; i < (int)m; i++)
    if (!i || all[keep[i]].search != all[keep[i - 1]].search)
      starts.push_back(i);
  starts.push_back(m);
  int nf = 1 + count(names.begin(), names.end(), ' ');
  vector<float> output(m * nf);
  atomic<int> current{0};
  auto worker = [&]() {
    for (;;) {
      int g = current++;
      if (g + 1 >= (int)starts.size())
        break;
      int beg = starts[g], ng = starts[g + 1] - beg;
      Text q = parse(Q[all[keep[beg]].q]);
      vector<Text> titles;
      titles.reserve(ng);
      unordered_map<string, int> cnt, first, begin, end;
      cnt.reserve(ng * 8);
      for (int j = beg; j < beg + ng; j++) {
        titles.emplace_back(parse(T[all[keep[j]].t]));
        const Text &t = titles.back();
        for (auto &w : t.words)
          cnt[w]++;
        if (!t.words.empty())
          first[t.words[0]]++;
        begin[t.flat.substr(0, 8)]++;
        end[t.flat.substr(t.flat.size() > 8 ? t.flat.size() - 8 : 0)]++;
      }
      for (int j = 0; j < ng; j++) {
        const Text &t = titles[j];
        const string &z = t.flat;
        float *out = output.data() + size_t(j + beg) * nf;
        auto add = [&](float v) { *out++ = v; };
        float tq = max<size_t>(1, q.words.size()),
              tt = max<size_t>(1, t.words.size());
        float qn = max<size_t>(1, q.flat.size()), tn = max<size_t>(1, z.size()),
              len = max(1, t.len);
        add(q.len);
        add(q.words.size());
        add(q.nums);
        add(t.len);
        add(t.words.size());
        add(t.nums);
        add(t.digits);
        add(t.caps);
        add(t.lat);
        add(t.marks);
        add(t.lat / len);
        add(t.digits / len);
        add(q.flat == z);
        add(has(z, q.flat.c_str()));
        add(has(q.flat, z.c_str()));
        add(z.find(q.flat) == 0);
        float exact = 0, hits = 0, weight = 0, soft = 0, worst = 1, left = 0,
              right = 0, numer = 0, firstpos = 100, rare = 0, raresum = 0;
        int ix = 0;
        for (auto &w : q.words) {
          float best = 0;
          int pos = 0;
          for (auto &v : t.words) {
            float sc = simword(w, v);
            best = max(best, sc);
            if (sc > .78)
              firstpos = min(firstpos, (float)pos);
            pos++;
          }
          if (best == 1) {
            exact++;
            if (number(w))
              numer++;
          }
          float r = log(1.f + (ng + 1.f) / (cnt[w] + 1.f));
          rare += r * best;
          raresum += r;
          if (!ix++)
            left = best;
          right = best;
          worst = min(worst, best);
          soft += best;
          hits += best * w.size();
          weight += w.size();
        }
        add(exact / tq);
        add(exact / tt);
        add(hits / max(1.f, weight));
        add(soft / tq);
        add(worst);
        add(right);
        add(left);
        add(numer);
        add(q.nums ? numer / q.nums : -1);
        add(t.nums - numer);
        float tri = intersection(q.tri, t.tri);
        add(tri / max<size_t>(1, q.tri.size()));
        add(tri / max<size_t>(1, t.tri.size()));
        add(2 * tri / max<size_t>(1, t.tri.size() + q.tri.size()));
        float cc = common(q.flat, z);
        add(cc / qn);
        add(cc);
        add(firstpos);
        add(rare / max(.001f, raresum));
        float pop = 0, popmax = 0, ov = 0;
        for (auto &w : t.words) {
          float a = float(cnt[w] - 1) / ng;
          pop += a;
          popmax = max(a, popmax);
          ov += a > .15;
        }
        add(pop / tt);
        add(popmax);
        add(ov);
        add(t.words.empty() ? 0 : first[t.words[0]]);
        add(begin[z.substr(0, 8)]);
        add(end[z.substr(z.size() > 8 ? z.size() - 8 : 0)]);
        add(has(z, "novy") || has(z, "novai") || has(z, "novoe") ||
            has(z, "novyh") || has(z, "novu") || has(z, "new") ||
            has(z, "novye"));
        add(has(z, "bu") || has(z, "sostoyan") || has(z, "probeg"));
        add(has(z, "razbor") || has(z, "zapchast") || has(z, "neisprav") ||
            has(z, "neraboch") || has(z, "defekt") || has(z, "arend") ||
            has(z, "zapchasti") || has(z, "sloman") || has(z, "remont"));
        add(has(z, "skidk") || has(z, "garanti") || has(z, "dostavk") ||
            has(z, "aktsiy") || has(z, "nalichii") || has(z, "optom") ||
            has(z, "zakaz"));
        if (out - output.data() != size_t(j + beg + 1) * nf)
          abort();
      }
    }
  };
  vector<thread> pool;
  for (int i = 0; i < stoi(argv[2]); i++)
    pool.emplace_back(worker);
  for (auto &t : pool)
    t.join();
  ofstream bin("lexical.bin", ios::binary);
  bin.write((char *)output.data(), 4 * output.size());
  ofstream("lexical.names") << names << "\n";
  cerr << m << " rows, " << nf << " lexical features" << endl;
}
#endif
