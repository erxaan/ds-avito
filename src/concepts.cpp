#define ONLY_TEXT_HELPERS
#include "lexical.cpp"
#undef ONLY_TEXT_HELPERS
#include <sstream>
#include <unordered_set>
using ID=uint32_t;
using List=vector<ID>;
unordered_map<string,ID> vocab;
inline uint64_t combine(ID a,ID b){return (uint64_t(a)<<32) | b;}
inline List convert(const string &x){
  Text src=parse(x);
  List out;
  for(string w:src.words){
    if(w.empty())continue;
    if(w.size()==1 && !number(w) && string("vksio").find(w)!=string::npos) continue;
    if (w=="zhenskaya"||w=="zhenskie"||w=="zhenskii"||w=="zhenskih"||w=="zhenskuyu")w="zhensk";
    if (w=="muzhskaya"||w=="muzhskoi"||w=="muzhskie"||w=="muzhskih")w="muzhsk";
    if(w.size()>=7&&!number(w)){
      for(auto x:{"ami","yah","aya","uyu","ogo","omu","ie","ii","oi","oe","ye","yh","ah","ov","om","yi","a","i","y","u"}){
        size_t m=string(x).size();
        if(w.size()>m+3&&w.compare(w.size()-m,m,x)==0){w.resize(w.size()-m);break;}
      }
    }
    auto j=vocab.emplace(w,vocab.size()).first->second;
    if(find(out.begin(),out.end(),j)==out.end())out.push_back(j);
    if(out.size()==18)break;
  }
  return out;
}
int main(){
  ifstream f("words.txt");
  vector<List> Q,T;
  for(auto *L:{&Q,&T}){
    string l;getline(f,l);int n=stoi(l);L->reserve(n);
    for(int i=0;i<n;++i){getline(f,l);L->emplace_back(convert(l));}
  }
  ifstream rows("tokens.bin",ios::binary|ios::ate);
  vector<Row> a(rows.tellg()/sizeof(Row));rows.seekg(0);
  rows.read((char*)a.data(),a.size()*sizeof(Row));
  ifstream keep("ids.bin",ios::binary|ios::ate);
  vector<int64_t> use(keep.tellg()/8);keep.seekg(0);keep.read((char*)use.data(),use.size()*8);
  if(!keep||!rows)return 1;
  vector<int> sq(vocab.size()),st(vocab.size()),isnum(vocab.size());
  for(auto &kv:vocab)isnum[kv.second]=number(kv.first);
  for(auto &row:a){for(ID w:Q[row.q])sq[w]++;for(ID w:T[row.t])st[w]++;}
  unordered_map<uint64_t,int> count;
  count.reserve(6000000);
  for(auto &row:a){
    for(ID x:Q[row.q])if(sq[x]>=24)for(ID y:T[row.t]) if(st[y]>=6)count[combine(x,y)]++;
  }
  cerr<<"dictionary "<<vocab.size()<<" pairs "<<count.size()<<endl;
  string names="concept_cover concept_min concept_max concept_avg concept_extra concept_other concept_freq concept_title_specific concept_recall concept_prec concept_jaccard concept_extra_num concept_pop concept_first concept_rare concept_count concept_token_max concept_number_frac concept_missing concept_disagree";
  ofstream("concepts.names")<<names<<endl;
  int nf=1+std::count(names.begin(),names.end(),' ');
  vector<float> out(nf*use.size());
  vector<int> pos{0};
  for(int j=1;j<int(use.size());++j)if(a[use[j]].search!=a[use[j-1]].search)pos.push_back(j);
  pos.push_back(use.size());
  for(int k=0;k<int(pos.size())-1;++k){
    int lo=pos[k],hi=pos[k+1],sz=hi-lo;
    auto &q=Q[a[use[lo]].q];
    unordered_map<ID,int> local;
    for(int j=lo;j<hi;j++) for(ID w:T[a[use[j]].t]) local[w]++;
    for(int j=lo;j<hi;j++){
      auto &t=T[a[use[j]].t];float *v=out.data()+nf*j;
      const float nq=max<float>(1,q.size()),nt=max<float>(1,t.size());
      float minq=1,maxq=0,avgq=0,numq=0,nummatch=0,extra=0,common=0,ti=0,qi=0,same=0,other=0,np=0,missing=0;
      float pop=0,poptop=0,pt=0,tt=0,first=0,rare=0;
      float best[20]={};
      for(ID x:q){
        float mx=0,wt=log(1.f+float(a.size())/(sq[x]+40.f)); qi+=wt;
        bool eq=false;int id=0;
        for(ID y:t){
          float z=0;
          if(x==y) {z=1;same+=wt;common++;eq=true;}
          else if(st[y]>=6 && sq[x]>=24){
            auto it=count.find(combine(x,y));
            float c=it==count.end()?0:max(0,it->second-local[y]);
            float conf=c/(c+15.f);
            float assoc=c/sqrt((sq[x]-sz+150.f)*(st[y]-local[y]+60.f));
            float pmi=log1p((a.size()*c)/((sq[x]-sz+50.f)*(st[y]-local[y]+60.f)));
            z=conf*min(.92f,sqrt(assoc)*.9f+.045f*pmi);
          }
          best[id]=max(best[id],z);
          mx=max(z,mx);++id;
        }
        minq=min(minq,mx);maxq=max(maxq,mx);avgq+=mx;ti+=wt*mx;
        if(!eq){other+=mx;np++;if(local[x]>sz/4)missing++;}
        if(isnum[x]){numq++;nummatch+=eq;}
      }
      int ix=0;float uncommon=0;
      for(ID w:t){
        float idf=log(1.f+float(a.size())/(st[w]+40.f));
        float r=best[ix++];
        if(ix==1)first=r;
        if(r<1){extra=max(extra,r);uncommon+=isnum[w];}
        rare=max(rare,idf);tt+=idf;pt+=idf*r;
        pop+=log1p(st[w]);poptop=max(poptop,float(log1p(st[w])));
      }
      *v++=ti/max(.01f,qi);*v++=minq;*v++=maxq;*v++=avgq/nq;*v++=extra;*v++=other/max(1.f,np);
      *v++=qi/nq;*v++=pt/max(.01f,tt);*v++=same/max(.01f,qi);*v++=common/nt;*v++=common/(nt+nq-common);
      *v++=uncommon;*v++=pop/nt;*v++=first;*v++=rare;*v++=common;*v++=poptop;
      *v++=numq>0?nummatch/numq:-1;*v++=np;*v++=missing;
      if(v!=out.data()+nf*(j+1))return 2;
    }
  }
  ofstream bin("concepts.bin",ios::binary);bin.write((char*)out.data(),out.size()*4);
}
