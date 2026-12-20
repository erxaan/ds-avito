#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#undef ONLY_TEXT_HELPERS
#include <array>
struct Context { int nextq,prevq,next,prev; };
struct Prices {float lp,la,p;};
using vec=vector<int>;
using Bag=unordered_map<string,int>;
struct Market{float lp=0,la=0,p=0;int n=0;};
struct Page{Bag freq;int n=0;};
float dice(const vec&a,const vec&b){return 2.f*intersection(a,b)/max(1.f,float(a.size()+b.size()));}
int main(){
    ifstream words("words.txt");
    auto Q=getwords(words),T=getwords(words);
    vector<Text> qt;
    for(const auto &q:Q)qt.emplace_back(parse(q));
    ifstream rows("tokens.bin",ios::binary|ios::ate);
    vector<Row> a(rows.tellg()/sizeof(Row));rows.seekg(0);rows.read((char*)a.data(),a.size()*sizeof(Row));
    ifstream ids("ids.bin",ios::binary|ios::ate);
    vector<int64_t> use(ids.tellg()/8);ids.seekg(0);ids.read((char*)use.data(),use.size()*8);
    ifstream cx("qs.bin",ios::binary);vector<Context> c(use.size());cx.read((char*)c.data(),c.size()*sizeof(Context));
    ifstream pr("traj.bin",ios::binary);vector<Prices> z(a.size());pr.read((char*)z.data(),z.size()*sizeof(Prices));
    if(!ids || !rows||!cx||!pr)return 1;
    vector<int> starts;
    for(int i=0;i<int(a.size());i++)if(i==0||a[i].search!=a[i-1].search)starts.push_back(i);
    starts.push_back(a.size());
    const string names="next_match next_words next_new next_newfrac next_sim next_support next_dist next_unseen prev_match prev_words prev_new prev_newfrac prev_sim prev_support prev_dist prev_unseen token_ctr token_ctr_max token_price token_age token_density token_extra token_worst token_age_max token_pop token_ctr_weight token_new_price price_local_min price_local_max price_cluster age_cluster age_same title_siblings rare_sibling";
    int nf=1+count(names.begin(),names.end(),' ');
    vector<float> out(nf*use.size(),0);
    vector<int> g;
    for(int i=0;i<int(use.size());i++)if(i==0||a[use[i]].search!=a[use[i-1]].search)g.push_back(i);
    g.push_back(use.size());
    atomic<int> cursor{0};
    auto work=[&](){
       for(;;){
           int k=cursor++;
           if(k+1>=int(g.size()))return;
           int l=g[k],r=g[k+1],n=r-l;int u=use[l];
           const auto &q=qt[a[u].q];
           unordered_map<string,Market> market;
           Page page[2];int ref[2]={c[l].next,c[l].prev};int qry[2]={c[l].nextq,c[l].prevq};
           for(int side=0;side<2;side++)if(ref[side]>=0){
              int s=ref[side];
              for(int j=starts[s];j<starts[s+1];j++){
                for(auto &w:parse(T[a[j].t]).words)page[side].freq[w]++;
                page[side].n++;
              }
           }
           vector<Text> titles;float pm=0;
           for(int i=l;i<r;i++){
              auto &t=titles.emplace_back(parse(T[a[use[i]].t]));
              auto &val=z[use[i]];pm+=val.p;
              for(auto &w:t.words){auto &m=market[w];m.lp+=val.lp;m.la+=val.la;m.p+=val.p;m.n++;}
           }
           pm/=n;
           for(int i=l;i<r;i++){
              auto &t=titles[i-l];auto v=z[use[i]];
              float *o=out.data()+nf*i;
              for(int side=0;side<2;side++){
                 if(ref[side]<0){o+=8;continue;}
                 auto &alt=qt[qry[side]];
                 float words=0,extra=0,excnt=0,supp=0,seen=0,unseen=0;
                 for(auto &w:alt.words){
                    float mx=0,prior=0;
                    for(auto &f:t.words)mx=max(mx,simword(w,f));
                    for(auto &f:q.words)prior=max(prior,simword(w,f));
                    words+=mx;
                    if(prior<.7){extra+=mx;excnt++;}
                 }
                 for(auto &w:t.words){
                    float freq=page[side].freq[w]/float(page[side].n);
                    supp+=freq;seen+=freq-(market[w].n-1.f)/max(1,n-1);
                    unseen+=freq==0;
                 }
                 float nt=max(1.f,float(t.words.size()));
                 *o++=dice(t.tri,alt.tri);*o++=words/max(1.f,float(alt.words.size()));*o++=extra;
                 *o++=extra/max(1.f,excnt);*o++=dice(q.tri,alt.tri);*o++=supp/nt;*o++=seen/nt;*o++=unseen/nt;
              }
              float ps=0,pmax=-1,pmin=1,ag=0,price=0,dense=0,xtra=0,amax=-10,pop=0,wp=0,tprice=0,total=0;
              for(auto &w:t.words){
                 auto &m=market[w];if(m.n<2)continue;
                 float p=(m.p-v.p-pm*(m.n-1))/(m.n+1.f),lp=(m.lp-v.lp*m.n)/(m.n+.5f),la=(m.la-v.la*m.n)/(m.n+.5f);
                 float idf=log(1.f+n/float(m.n));
                 ps+=p;price+=lp;ag+=la;pmax=max(pmax,p);pmin=min(pmin,p);dense++;amax=max(amax,la);
                 if(find(q.words.begin(),q.words.end(),w)==q.words.end()){xtra+=p*idf;tprice+=lp*idf;}
                 wp+=p*idf;total+=idf;pop+=m.n;
              }
              float norm=max(1.f,dense);
              *o++=ps/norm;*o++=dense?pmax:0;*o++=price/norm;*o++=ag/norm;
              *o++=dense/max(1.f,float(t.words.size()));*o++=xtra;
              *o++=dense?pmin:0;*o++=dense?amax:0;*o++=pop/(n*norm);*o++=wp/max(.01f,total);*o++=tprice;
              float below=12,above=12,cnt=0,around=0,sim=0,sibs=0,close=0;
              for(int j=l;j<r;j++)if(j!=i){
                  auto &w=z[use[j]];
                  float dp=w.lp-v.lp,da=abs(expm1(w.la)-expm1(v.la));
                  if(dp>=0)above=min(dp,above);if(dp<=0)below=min(-dp,below);
                  cnt+=abs(dp)<.3f;around+=abs(w.la-v.la)<.2f;sim+=da<.025;
                  sibs+=da<.4f&&abs(dp)<.15f;
                  close+=da<.1f&&a[use[j]].t==a[use[i]].t;
              }
              *o++=below;*o++=above;*o++=cnt/n;*o++=around/n;*o++=sim;*o++=sibs;*o++=close;
              if(o!=out.data()+nf*(i+1))abort();
           }
       }
    };
    thread second(work);work();second.join();
    ofstream("trajectory.names")<<names<<endl;
    ofstream fo("trajectory.out",ios::binary);fo.write((char*)out.data(),out.size()*sizeof(float));
}
