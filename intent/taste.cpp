#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#include <array>
#include <numeric>
#include <unordered_set>
using Words = vector<int>;
using Key = uint64_t;
struct Attr {
  float day, lp, age, p, actual, base, contact, user;
};
struct Stat {
  double y = 0, exposure = 0, sale = 0, sum = 0;
  int count = 0;
  void put(Attr x) {
    y += x.actual;
    exposure += x.base;
    sale += x.contact;
    sum += x.lp;
    count++;
  }
  float odds() const { return log((y + 3) / (exposure + 3)); }
  float response() const { return (y - exposure) / sqrt(exposure + 5.); }
};
struct RowStats {
  int n = 0;
  double lp = 0, la = 0, p = 0, pp = 0;
  void put(Attr v) {
    lp += v.lp;
    la += v.age;
    p += v.p;
    pp += v.lp * v.lp;
    n++;
  }
};
unordered_map<string, int> ids;
vector<bool> digit;
Words parse_tokens(string s) {
  auto a = parse(s);
  Words out;
  for (string w : a.words) {
    if (!number(w) && w.size() <= 1)
      continue;
    if (!number(w) && w.size() > 6) {
      for (string f : {"aya", "ogo", "ye", "ii", "oe", "oi", "ie", "yy", "yh",
                       "ah", "ov", "om", "yi", "a", "i", "y", "u"})
        if (w.size() >= 4 + f.size() &&
            w.compare(w.size() - f.size(), f.size(), f) == 0) {
          w.resize(w.size() - f.size());
          break;
        }
    }
    auto it = ids.emplace(w, ids.size());
    if (it.second)
      digit.push_back(number(w));
    int v = it.first->second;
    if (find(out.begin(), out.end(), v) == out.end())
      out.push_back(v);
    if (out.size() == 14)
      break;
  }
  return out;
}
inline Key pairid(int x, int y) { return (Key(x) << 32) | unsigned(y); }
template <class T> vector<T> readbin(string path) {
  ifstream f(path, ios::binary | ios::ate);
  if (!f)
    throw runtime_error(path);
  auto n = size_t(f.tellg());
  vector<T> r(n / sizeof(T));
  if (n % sizeof(T))
    throw runtime_error("shape");
  f.seekg(0);
  f.read((char *)r.data(), n);
  if (!f)
    throw runtime_error("read");
  return r;
}
int main() {
  ifstream f("words.txt");
  vector<Words> queries, titles;
  for (auto *L : {&queries, &titles}) {
    string line;
    getline(f, line);
    int n = stoi(line);
    L->reserve(n);
    for (int i = 0; i < n; ++i) {
      getline(f, line);
      L->push_back(parse_tokens(line));
    }
  }
  auto rows = readbin<Row>("tokens.bin");
  auto use = readbin<int64_t>("ids.bin");
  auto z = readbin<Attr>("attrs.bin");
  int n = use.size();
  if (z.size() != use.size())
    return 2;
  vector<int> freq(ids.size()), qfreq(ids.size());
  for (auto &r : rows) {
    for (int w : titles[r.t])
      freq[w]++;
    for (int w : queries[r.q])
      qfreq[w]++;
  }
  vector<Stat> token(ids.size());
  unordered_map<Key, Stat> joint;
  joint.reserve(2400000);
  vector<int> start = {0};
  for (int i = 1; i < n; i++)
    if (rows[use[i]].search != rows[use[i - 1]].search)
      start.push_back(i);
  start.push_back(n);
  const string names =
      "token_pref token_high token_low token_first token_rest token_num "
      "token_contact token_pair token_best token_worst token_rank token_long "
      "token_word_count token_price_rel token_price_max token_price_min "
      "token_user token_rarity token_pos local_worth local_price local_max "
      "local_min local_age local_style local_prior local_ctr local_related "
      "local_disk local_specific local_worst local_num local_pref local_below "
      "local_budget local_med local_new local_expensive local_rare";
  int nf = 1 + count(names.begin(), names.end(), ' ');
  vector<float> out(size_t(n) * nf);
  for (int day : {0, 1, 2, 3, 4, 8}) {
    for (int g = 0; g + 1 < (int)start.size(); g++) {
      int l = start[g], r = start[g + 1];
      if (min(8, int(z[l].day)) != day)
        continue;
      const auto &q = queries[rows[use[l]].q];
      unordered_map<int, RowStats> context;
      float mi = 0;
      for (int j = l; j < r; j++) {
        mi += z[j].lp;
        for (int w : titles[rows[use[j]].t])
          context[w].put(z[j]);
      }
      mi /= (r - l);
      for (int j = l; j < r; j++) {
        auto &t = titles[rows[use[j]].t];
        const Attr v = z[j];
        float *o = &out[size_t(nf) * j];
        float sum = 0, maxv = -5, minv = 5, other = 0, num = 0, cnt = 0,
              contact = 0, rep = 0, maxdev = -20, mindev = 20, dev = 0, up = 0,
              known = 0, first = 0;
        float cmp = 0, mx = -5, mn = 5, top = 0, all = 0, common = 0, loc = 0,
              maxl = -20, minl = 20, la = 0, scale = 0, prior = 0;
        float px = 0, aff = 0, dm = 0, sp = 0, dis = 0, dig = 0, pref = 0,
              below = 0, closer = 0, median = 0, newer = 0, hi = 0, rare = 0;
        for (int w : t) {
          const Stat &st = token[w];
          bool described = find(q.begin(), q.end(), w) != q.end();
          float e = st.odds();
          sum += e;
          cnt++;
          maxv = max(maxv, e);
          minv = min(minv, e);
          if (w == t.front())
            first = e;
          if (!described)
            other += e;
          if (digit[w])
            num += e;
          contact += (st.sale - .022f * st.y) / (st.y + 10.f);
          rep += log1p(st.count);
          if (st.count > 2) {
            float diff = v.lp - st.sum / st.count;
            maxdev = max(maxdev, diff);
            mindev = min(mindev, diff);
            dev += diff;
            known++;
            up += abs(v.user - (v.lp - diff));
          }
          float pair = 0;
          for (int x : q)
            if (x != w) {
              auto it = joint.find(pairid(x, w));
              if (it == joint.end())
                continue;
              float z = it->second.odds();
              if (abs(z) > abs(pair))
                pair = z;
            }
          mx = max(mx, pair);
          mn = min(mn, pair);
          cmp += pair;
          top += e * pair;
          const RowStats &a = context[w];
          float idf = log((float(rows.size()) + 10) / (freq[w] + 10));
          all += idf;
          common += float(a.n) / (r - l);
          if (a.n == 1) {
            rare += idf;
            continue;
          }
          float k = a.n - 1;
          float m = (a.lp - v.lp) / k, pp = (a.p - v.p) / k;
          float sigma =
              sqrt(max(0., (a.pp - v.lp * v.lp) / k - double(m) * m) + .08);
          float lp = (v.lp - m) / sigma;
          float val = log1p(float(r - l) / a.n) * k / (k + 3.f);
          loc += val * lp;
          maxl = max(maxl, lp);
          minl = min(minl, lp);
          la += val * (v.age - (a.la - v.age) / k);
          scale += val;
          prior += val * (mi - m);
          px += val * (v.p - pp);
          aff += val * pp;
          dm += val * abs(lp);
          sp += val * idf;
          dis += val * abs(pp);
          dig += digit[w] * val * lp;
          pref += val * e;
          below += val * (v.lp < m);
          closer += val * abs(v.user - m);
          median += val * (abs(v.user - m) - abs(v.lp - v.user));
          newer += val * (v.age < (a.la - v.age) / k);
          hi += val * max(lp, 0.f);
        }
        float total = max(cnt, 1.f), adj = max(1.f, scale);
        auto add = [&](float x) { *o++ = x; };
        add(sum / total);
        add(cnt ? maxv : 0);
        add(cnt ? minv : 0);
        add(first);
        add(other / sqrt(total));
        add(num);
        add(contact / total);
        add(cmp / total);
        add(cnt ? mx : 0);
        add(cnt ? mn : 0);
        add(top / total);
        add(sum / sqrt(total));
        add(rep / total);
        add(dev / max(1.f, known));
        add(known ? maxdev : 0);
        add(known ? mindev : 0);
        add(up / max(1.f, known));
        add(all / total);
        add(common / total);
        add(-dm / adj);
        add(loc / adj);
        add(scale ? maxl : 0);
        add(scale ? minl : 0);
        add(la / adj);
        add(scale);
        add(prior / adj);
        add(px / adj);
        add(aff / adj);
        add(dis / adj);
        add(sp / adj);
        add(dm);
        add(dig / adj);
        add(pref / adj);
        add(below / adj);
        add(closer / adj);
        add(median / adj);
        add(newer / adj);
        add(hi / adj);
        add(rare / total);
        if (o != &out[0] + size_t(nf) * (j + 1))
          return 3;
      }
    }
    // обновляем статистики после расчёта всех строк дня
    // на тесте статистики не обновляем
    if (day >= 8)
      break;
    for (int i = 0; i < n; i++)
      if (int(z[i].day) == day) {
        auto &a = rows[use[i]];
        for (int w : titles[a.t]) {
          token[w].put(z[i]);
          if (freq[w] > 40)
            for (int x : queries[a.q])
              if (w != x && qfreq[x] > 80)
                joint[pairid(x, w)].put(z[i]);
        }
      }
    cerr << "History through day " << day << ": " << joint.size() << " pairs"
         << endl;
  }
  ofstream("taste.names") << names << endl;
  ofstream file("taste.bin", ios::binary);
  file.write((char *)out.data(), out.size() * sizeof(float));
  return file ? 0 : 4;
}
