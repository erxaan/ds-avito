// сходство объявлений внутри выдачи
#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#undef ONLY_TEXT_HELPERS
#include <array>
struct Num {
  float log_price, log_age, p, seen, user_price;
};
struct Gram {
  vector<int> tri;
  string flat;
};
struct Obj {
  Text t;
  Num values;

  float match;
};
static float dice(const vector<int> &x, const vector<int> &y) {
  return 2.f * intersection(x, y) / max(1.f, float(x.size() + y.size()));
}
static vector<int> make_grams(const string &s) {
  // байтовые n-граммы
  vector<int> out;
  uint32_t h = 0;
  for (int i = 0; i < int(s.size()); i++) {
    unsigned char c = s[i];
    if (c >= 'A' && c <= 'Z')
      c += 32;
    h = h * 256 + c;
    if (i >= 3)
      out.push_back(int(h));
  }
  sort(out.begin(), out.end());
  return out;
}
static float overlap(const string &q, const string &t) {
  if (q.empty() || t.empty())
    return 0;
  // наибольшая общая подпоследовательность
  vector<int> prev(t.size() + 1);
  for (auto a : q) {
    int diag = 0;
    for (int j = 1; j <= int(t.size()); j++) {
      int tmp = prev[j];
      prev[j] = a == t[j - 1] ? diag + 1 : max(prev[j], prev[j - 1]);
      diag = tmp;
    }
  }
  return prev.back();
}
int main(int argc, char **argv) {
  ifstream f("words.txt");
  auto Q = getwords(f), T = getwords(f);
  ifstream t("tokens.bin", ios::binary | ios::ate);
  vector<Row> all(t.tellg() / sizeof(Row));
  t.seekg(0);
  t.read((char *)all.data(), all.size() * sizeof(Row));
  ifstream a("ids.bin", ios::binary | ios::ate);
  vector<int64_t> ids(a.tellg() / 8);
  a.seekg(0);
  a.read((char *)ids.data(), ids.size() * 8);
  int m = ids.size();
  vector<Num> nums(m);
  ifstream b("values.bin", ios::binary);
  b.read((char *)nums.data(), m * sizeof(Num));
  if (!a || !t || !b)
    return 1;
  vector<int> start;
  for (int j = 0; j < m; j++)
    if (!j || all[ids[j]].search != all[ids[j - 1]].search)
      start.push_back(j);
  start.push_back(m);
  string columns =
      "raw_dice raw_recall lcs_rec lcs_prec lcs_dice equal_len match_blend "
      "contrast_lcs contrast_raw contrast_text digitq digit_overlap digit_dist "
      "same_digits exact_start lenfirst n_competitors price_neighbors "
      "price_match_nn relative_price_sim relative_price_top similar_max "
      "similar_avg similar_user similar_ctr relative_ctr_sim age_sim "
      "relative_ctr_price user_gain downside upside familiar_text "
      "strong_compete";
  int nf = 1 + count(columns.begin(), columns.end(), ' ');
  vector<float> output(size_t(m) * nf);
  atomic_int next{0};
  auto work = [&]() {
    for (;;) {
      int gi = next++;
      if (gi + 1 >= int(start.size()))
        break;
      int i = start[gi], end = start[gi + 1], n = end - i;
      const string &qs = Q[all[ids[i]].q];
      const Text q = parse(qs);
      auto rawq = make_grams(qs);
      vector<Obj> items;
      items.reserve(n);
      float sm = 0, sl = 0, sr = 0;
      for (int j = i; j < end; ++j) {
        const auto &ts = T[all[ids[j]].t];
        auto text = parse(ts);
        auto raw = make_grams(ts);
        float l = overlap(q.flat, text.flat), s1 = max(1, int(q.flat.size())),
              s2 = max(1, int(text.flat.size()));
        float lr = l / s1, lp = l / s2, ld = 2 * l / (s1 + s2);
        float dr = dice(rawq, raw),
              rr = float(intersection(rawq, raw)) / max(1, int(rawq.size()));
        float blend =
            .25 * ld + .25 * lr + .25 * rr + .25 * dice(q.tri, text.tri);
        sm += blend;
        sl += ld;
        sr += dr;
        float *o = output.data() + j * nf;
        *o++ = dr;
        *o++ = rr;
        *o++ = lr;
        *o++ = lp;
        *o++ = ld;
        *o++ = abs(s1 - s2);
        *o++ = blend;
        items.push_back({std::move(text), nums[j], blend});
      }
      vector<float> sim(n * n);
      for (int j = 0; j < n; ++j)
        for (int k = 0; k < j; k++) {
          auto &x = items[j];
          auto &y = items[k];
          float w = dice(x.t.tri, y.t.tri);
          sim[k * n + j] = sim[j * n + k] = w;
        }
      for (int j = 0; j < n; ++j) {
        float *r = output.data() + (i + j) * nf, *o = r + 7;
        auto &x = items[j];
        auto &u = x.values;
        *o++ = r[4] - sl / n;
        *o++ = r[0] - sr / n;
        *o++ = x.match - sm / n;
        int dn = 0;
        float dis = 0;
        for (auto &qword : q.words)
          if (number(qword)) {
            float best = 2;
            for (auto &w : x.t.words)
              if (number(w)) {
                if (qword == w) {
                  best = 0;
                  break;
                }
                if (qword.size() <= 9 && w.size() <= 9)
                  best = min(best, (float)abs(log1p(atof(w.c_str())) -
                                              log1p(atof(qword.c_str()))));
              }
            dn += best == 0;
            dis += best;
          }
        *o++ = q.nums;
        *o++ = dn;
        *o++ = q.nums ? dis / q.nums : -1;
        *o++ = dn == q.nums && q.nums == x.t.nums;
        *o++ = !q.words.empty() && !x.t.words.empty() &&
               q.words.front() == x.t.words.front();
        *o++ = x.t.words.empty() ? 0 : x.t.words[0].size();
        float competitors = 0, pricecnt = 0, bprice = 0, sw = 0, pw = 0,
              ctrw = 0, aw = 0, cw = 0, cprice = 0, psum = 0, psumw = 0, ss = 0,
              smax = 0, su = -1, sp = 0, down = 0, up = 0, side = 0, fam = -1,
              heavy = 0;
        for (int k = 0; k < n; k++)
          if (j != k) {
            auto &y = items[k];
            auto &v = y.values;
            const float w = sim[j * n + k], dp = u.log_price - v.log_price,
                        du = u.user_price - v.user_price;
            if (w > smax) {
              smax = w;
              bprice = dp;
            }
            if (v.seen > 0)
              fam = max(fam, w);
            if (v.p > u.p && w > .5)
              competitors++;
            if (abs(dp) < .12)
              pricecnt++;
            float ws = w * w * w + .0001f;
            sw += ws;
            pw += dp * ws;
            ctrw += v.p * ws;
            aw += ws * (u.log_age - v.log_age);
            ss += w;
            if (abs(dp) < .35) {
              cw++;
              cprice += v.p;
            }
            if (u.user_price >= 0 && v.user_price >= 0)
              side += du < 0;
            if (y.match >= x.match - .04) {
              up += dp < -.05;
              down += dp > .05;
              heavy += v.p > u.p && v.log_price <= u.log_price &&
                       v.log_age < u.log_age;
            }
            float wt = exp(8 * y.match) * (.2 + v.p);
            psum += dp * wt;
            psumw += wt;
            if (v.p > sp) {
              su = w;
              sp = v.p;
            }
          }
        *o++ = competitors;
        *o++ = pricecnt;
        *o++ = bprice;
        *o++ = pw / max(sw, .00001f);
        *o++ = psum / max(psumw, .00001f);
        *o++ = smax;
        *o++ = ss / n;
        *o++ = su;
        *o++ = ctrw / max(sw, .00001f);
        *o++ = u.p - ctrw / max(sw, .00001f);
        *o++ = aw / max(sw, .00001f);
        *o++ = cw ? u.p - cprice / cw : 0;
        *o++ = side / n;
        *o++ = down / n;
        *o++ = up / n;
        *o++ = fam;
        *o++ = heavy;
        if (o - r != nf)
          abort();
      }
    }
  };
  vector<thread> pool;
  for (int j = 0; j < 3; j++)
    pool.emplace_back(work);
  for (auto &t : pool)
    t.join();
  ofstream("sim.names") << columns << endl;
  ofstream out("sim.bin", ios::binary);
  out.write((char *)output.data(), output.size() * sizeof(float));
  cout << "Features " << nf << ", rows " << m << endl;
}
