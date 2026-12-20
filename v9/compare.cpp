#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
struct Doc {
  const int *first, *last;
  unsigned flags;
  float total;
  int count() const { return int(last - first); }
  bool has(int term) const { return find(first, last, term) != last; }
};
// признаки текущей выдачи и частоты слов в корпусе
// метки действий не используются
extern "C" int compare(int n, const int *bounds, const int *q, const int *t,
                       const int *ptr, const int *ids, const int *code,
                       const float *idf, const float *lp, const float *age,
                       const float *ctr, const float *seen, const float *budget,
                       float *out, int width) {
  auto doc = [&](int i) {
    Doc d{ids + ptr[i], ids + ptr[i + 1], 0, 0};
    for (auto u = d.first; u != d.last; ++u) {
      d.total += idf[*u];
      d.flags |= code[*u];
    }
    return d;
  };
  for (int g = 0; g < n; g++) {
    const int beg = bounds[g], end = bounds[g + 1];
    const Doc Q = doc(q[beg]);
    vector<Doc> docs;
    for (int i = beg; i < end; i++)
      docs.push_back(doc(t[i]));
    vector<float> focus;
    for (auto u = Q.first; u != Q.last; ++u) {
      int k = 0;
      for (auto &d : docs)
        k += d.has(*u);
      focus.push_back(1 + log(float(end - beg + 1) / (k + 1)));
    }
    vector<float> rel(end - beg);
    float high = 0;
    for (int i = beg; i < end; i++) {
      const Doc &d = docs[i - beg];
      float *cur = out + i * width;
      int k = 0;
      auto add = [&](float v) { cur[k++] = v; };
      int num = 0, model = 0, total = 0;
      float shared = 0, central = 0, miss = 0, front = 0;
      unsigned exact = 0;
      for (auto u = Q.first; u != Q.last; ++u) {
        if (d.has(*u)) {
          shared += idf[*u];
          central += focus[u - Q.first];
          total++;
          num += !!(code[*u] & (1 << 16));
          model += !!(code[*u] & (1 << 17));
          exact |= code[*u];
          front += 1.f / (1 + int(find(d.first, d.last, *u) - d.first));
        } else
          miss = max(miss, idf[*u]);
      }
      int extra = 0;
      for (auto u = d.first; u != d.last; ++u)
        extra += !!(code[*u] & (1 << 16)) && !Q.has(*u);
      float recall = shared / max(.01f, Q.total),
            prec = shared / max(.01f, d.total);
      float discr =
          central / max(.001f, accumulate(focus.begin(), focus.end(), 0.f));
      rel[i - beg] = .45f * recall + .3f * discr + .25f * prec;
      high = max(high, rel[i - beg]);
      add(recall);
      add(prec);
      add(discr);
      add(miss);
      add(total);
      add(front);
      add(num);
      add(model);
      add(extra);
      add(Q.count() > 0 && Q.count() == total);
      for (int j = 0; j < 16; j++)
        add(!!(d.flags & (1 << j)));
      for (int j : {10, 11, 12, 13, 16, 17}) {
        const int flag = 1 << j;
        add((Q.flags & flag)
                ? ((exact & flag) ? 1 : ((d.flags & flag) ? -1 : 0))
                : 0);
      }
      unsigned gender = (7 << 7);
      add((d.flags & gender) && (Q.flags & gender) &&
          !(d.flags & Q.flags & gender));
      add(!!(Q.flags & d.flags & gender));
      if (k != 34)
        return -1;
    }
    for (int i = beg; i < end; i++) {
      const Doc &d = docs[i - beg];
      int k = 34;
      auto add = [&](float v) { out[i * width + k++] = v; };
      float norm = .000001f, nearest = 0, delta = 0, dp = 0, da = 0, disp = 0,
            cheaper = 0;
      float highest = 0, exactprice = 0, demand = 0, onview = 0, diff = 0,
            confidence = 0;
      float similar = 0, similar_age = 0, similar_price = 0, meanrel = 0;
      for (int j = beg; j < end; j++) {
        if (i == j)
          continue;
        auto &other = docs[j - beg];
        float share = 0, sharedextra = 0;
        for (auto u = d.first; u != d.last; ++u)
          if (other.has(*u)) {
            share += idf[*u];
            if (!Q.has(*u))
              sharedextra += idf[*u];
          }
        float closeness = 2 * share / max(0.01f, d.total + other.total);
        float alike =
            closeness -
            .08f * min(3, __builtin_popcount((d.flags ^ other.flags) & 0x67df));
        float w = expf(8 * (alike - 1));
        float cost = lp[i] - lp[j];
        norm += w;
        delta += w * cost;
        dp += w * (ctr[i] - ctr[j]);
        da += w * (age[i] - age[j]);
        disp += w * abs(cost);
        cheaper += w * (cost < 0);
        demand += w * (ctr[i] > ctr[j]);
        exactprice += w * (cost == 0);
        if (alike > nearest) {
          nearest = alike;
          diff = cost;
          confidence = ctr[i] - ctr[j];
        }
        highest = max(highest, sharedextra);
        onview = max(onview, closeness * seen[j]);
        float wt = expf(9 * (rel[j - beg] - high));
        similar += wt;
        similar_age += wt * (age[i] - age[j]);
        similar_price += wt * cost;
        meanrel += rel[j - beg];
      }
      add(rel[i - beg]);
      add(rel[i - beg] - high);
      add(rel[i - beg] - meanrel / max(1, end - beg - 1));
      add(log1pf(norm * 20));
      add(nearest);
      add(highest);
      add(onview);
      add(delta / norm);
      add(abs(delta / norm));
      add(dp / norm);
      add(da / norm);
      add(disp / norm);
      add(cheaper / norm);
      add(demand / norm);
      add(exactprice / norm);
      add(diff);
      add(confidence);
      add(abs(diff));
      add(similar_age / max(.001f, similar));
      add(similar_price / max(.001f, similar));
      add(abs(similar_price / max(.001f, similar)));
      add(budget[i] > -990 ? abs(budget[i] - delta / norm) - abs(budget[i])
                           : 0);
      if (k != width)
        return -2;
    }
  }
  return 0;
}
