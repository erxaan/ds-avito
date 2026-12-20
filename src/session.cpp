#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#undef ONLY_TEXT_HELPERS
#include <sstream>
struct Context { int group, item; float lp, ref, signal; };
struct Page {int start, end, query;float ref;};
struct Hint {int group, item, title;float lp;};
int main(){
    ifstream words("words.txt");
    auto Q=getwords(words),T=getwords(words);
    vector<Text> qt;
    for(const auto &q:Q) qt.emplace_back(parse(q));
    ifstream rows("tokens.bin",ios::binary|ios::ate);
    vector<Row> a(rows.tellg()/sizeof(Row));rows.seekg(0);
    rows.read((char*)a.data(),a.size()*sizeof(Row));
    ifstream meta("session.bin",ios::binary);
    vector<Context> c(a.size());
    meta.read((char*)c.data(),a.size()*sizeof(Context));
    ifstream ids("ids.bin",ios::binary|ios::ate);
    vector<int64_t> use(ids.tellg()/8);ids.seekg(0);
    ids.read((char*)use.data(),use.size()*8);
    if(!ids || !rows || !meta) return 1;
    vector<Page> pages;
    vector<vector<int>> related(a.back().search+1);
    vector<vector<Hint>> hint(related.size());
    for(int i=0;i<int(a.size());i++){
       int z=c[i].group;
       if(int(pages.size())==a[i].search){
           pages.push_back({i,i,a[i].q,c[i].ref});
           related[z].push_back(a[i].search);
       }
       pages.back().end=i+1;
       if(c[i].signal>0)hint[z].push_back({a[i].search,c[i].item,a[i].t,c[i].lp});
    }
    const string names="other_q_cover other_q_precision other_q_affinity other_q_shared other_q_count other_price_min other_price_error other_price_dist other_price_signed other_price_spread affinity_delta neighbor_hint neighbor_price_hint neighbor_avg_hint hint_count hint_same_price hint_same_title";
    istringstream words1(names);int nf=0;string w;while(words1>>w)nf++;
    int n=use.size();
    vector<float> x(n*nf,-1);
    vector<int> starts;
    for(int i=0;i<n;i++)if(i==0||a[use[i]].search!=a[use[i-1]].search)starts.push_back(i);
    starts.push_back(n);
    atomic<int> tick{0};
    auto work=[&](){
       for(;;){
           int k=tick++;
           if(k+1>=int(starts.size())) return;
           int r=use[starts[k]],s=a[r].search,z=c[r].group;
           if(related[z].size()<=1)continue;
           vector<int> qs;
           vector<float> refs;
           vector<Hint> hints;
           vector<Text> ht;
           for(auto pg:related[z])if(pg!=s){
               if(pages[pg].query!=a[r].q) qs.push_back(pages[pg].query);
               refs.push_back(pages[pg].ref);
           }
           for(auto h:hint[z])if(h.group!=s){
               hints.push_back(h);ht.emplace_back(parse(T[h.title]));
               if(hints.size()>=60)break;
           }
           sort(qs.begin(),qs.end());qs.erase(unique(qs.begin(),qs.end()),qs.end());
           sort(refs.begin(),refs.end());float ref=(refs[(refs.size()-1)/2]+refs[refs.size()/2])*.5;
           for(int i=starts[k];i<starts[k+1];i++){
               int u=use[i];auto t=parse(T[a[u].t]);float *out=x.data()+i*nf;
               float lp=c[u].lp;
               float recall=0,precision=0,aff=0,shared=0,delta=-1;
               auto &first=qt[a[u].q];
               float current=2.f*intersection(t.tri,first.tri)/max(1.f,float(t.tri.size()+first.tri.size()));
               for(int q:qs){
                  auto &b=qt[q];
                  int common=intersection(t.tri,b.tri);
                  recall=max(recall,common/max(1.f,float(b.tri.size())));
                  precision=max(precision,common/max(1.f,float(t.tri.size())));
                  float sim=2.f*common/max(1.f,float(t.tri.size()+b.tri.size()));
                  aff=max(aff,sim);
                  float overlap=2.f*intersection(first.tri,b.tri)/max(1.f,float(first.tri.size()+b.tri.size()));
                  shared=max(shared,overlap);
                  delta=max(delta,sim-overlap);
               }
               out[0]=recall;out[1]=precision;out[2]=aff;out[3]=shared;out[4]=qs.size();
               float dist=20;
               for(float v:refs) dist=min(dist,abs(lp-v));
               out[5]=dist;out[6]=abs(lp-ref);out[7]=abs(lp-ref)-abs(lp-c[r].ref);
               out[8]=lp-ref;out[9]=refs.back()-refs.front();out[10]=qs.empty()?-1:aff-current;
               if(!hints.empty()){
                   float best=0,err=100,avg=0,cnt=0,eq=0,exact=0;
                   for(int j=0;j<int(hints.size());j++){
                      auto &h=hints[j];
                      if(h.item==c[u].item) continue;
                      float sim=2.f*intersection(ht[j].tri,t.tri)/max(1.f,float(ht[j].tri.size()+t.tri.size()));
                      best=max(best,sim);avg+=sim;cnt++;err=min(err,abs(lp-h.lp));
                      eq+=lp==h.lp;exact+=a[u].t==h.title;
                   }
                   if(cnt>0){out[11]=best;out[12]=err;out[13]=avg/cnt;out[14]=cnt;out[15]=eq;out[16]=exact;}
               }
           }
       }
    };
    thread second(work);work();second.join();
    ofstream("session.names")<<names<<endl;
    ofstream fo("session.out",ios::binary);fo.write((char*)x.data(),x.size()*sizeof(float));
}
