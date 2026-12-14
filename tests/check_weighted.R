# Run from the project root: Rscript path/to/check_weighted.R
# Only the temporary translation unit contains the diagnostic entry point.
stopifnot(file.exists("src/rf_openmp.cpp"))
source("R/setup.R")
suppressPackageStartupMessages(library(Rcpp))
src <- readLines("src/rf_openmp.cpp",encoding="UTF-8",warn=FALSE)
wrapper <- '
// [[Rcpp::export]]
NumericVector check_split(IntegerMatrix x, IntegerVector y, IntegerVector draws,
                          int bins, int leaf, double w, bool weighted) {
    int n=x.nrow(), p=x.ncol(), m=draws.size();
    std::vector<uint8_t> xx(x.begin(),x.end()), yy(y.begin(),y.end());
    std::vector<int> ids(draws.begin(),draws.end()), features(p), cand(p), cnt(bins), pos(bins);
    std::iota(features.begin(),features.end(),0);
    int npos=0;
    for(int i: ids) npos+=yy[i];
    auto s=find_best_split_subset(xx.data(),yy.data(),n,p,ids.data(),m,npos,
                                  bins,leaf,w,features,cnt,pos);
    Tree tr; tr.nodes.emplace_back();
    std::mt19937_64 rng(42);
    build_node_recursive(0,0,0,m,npos,ids,xx.data(),yy.data(),n,p,bins,1,
                         leaf,p,w,weighted,rng,features,cand,cnt,pos,tr);
    NumericVector ans=NumericVector::create(s.feature,s.threshold,s.gain,tr.nodes[0].prob,
        tr.nodes[0].feature,tr.nodes[0].threshold,NA_REAL,NA_REAL);
    if (tr.nodes[0].feature>=0) {
        ans[6]=tr.nodes[tr.nodes[0].left].prob;
        ans[7]=tr.nodes[tr.nodes[0].right].prob;
    }
    return ans;
}'
Rcpp::sourceCpp(code=paste(c(src,wrapper),collapse="\n"),cacheDir=tempdir())
# Independent reference enumerates every binary partition using row weights.
ref <- function(x,y,B,leaf,w) {
  a <- ifelse(y==1L,w,1)
  impurity <- function(ix) {
    pr <- weighted.mean(y[ix],a[ix])
    sum(a[ix])*(1-pr^2-(1-pr)^2)
  }
  parent <- impurity(rep(TRUE,length(y)))
  best <- c(-1,-1,0)
  for (j in seq_len(ncol(x))) for (b in 0:(B-2)) {
    L <- x[,j]<=b
    if (min(sum(L),sum(!L))<leaf) next
    g <- (parent-impurity(L)-impurity(!L))/sum(a)
    if (g>best[3]+1e-14) best <- c(j-1,b,g)
  }
  best
}
RNGkind("Mersenne-Twister","Inversion","Rejection")
rows <- list()
for (seed in 1:20) {
  set.seed(seed)
  B <- 8L; x <- matrix(sample.int(B,320,replace=TRUE)-1L,ncol=4)
  y <- as.integer(runif(80)<ifelse(x[,1]>=6,0.54,0.10))
  draws <- sample.int(80,80,replace=TRUE)
  xx <- x[draws,]; yy <- y[draws]
  for (w in c(1,1.5,3,5)) for (leaf in c(2L,8L)) {
    ex <- ref(xx,yy,B,leaf,w)
    for (weighted in c(FALSE,TRUE)) {
      got <- check_split(x,y,draws-1L,B,leaf,w,weighted)
      stopifnot(all(got[1:2]==ex[1:2]))
      # The recursive builder shuffles features, so ties may select another optimum.
      pr <- function(v) if(weighted) weighted.mean(v,ifelse(v==1L,w,1)) else mean(v)
      probs <- pr(yy)
      if (got[5]>=0) {
        L <- xx[,got[5]+1]<=got[6]
        stopifnot(min(sum(L),sum(!L))>=leaf)
        a <- ifelse(yy==1L,w,1)
        loss <- function(ix) {p <- weighted.mean(yy[ix],a[ix]); sum(a[ix])*2*p*(1-p)}
        stopifnot(abs((loss(rep(TRUE,80))-loss(L)-loss(!L))/sum(a)-ex[3])<1e-12)
        probs <- c(probs,pr(yy[L]),pr(yy[!L]))
      } else stopifnot(ex[1]==-1)
      err <- max(abs(probs-got[c(4,7,8)[seq_along(probs)]]))
      stopifnot(abs(got[3]-ex[3])<=1e-12,err<=1e-12)
      rows[[length(rows)+1]] <- data.frame(seed,w,leaf,weighted,feature=got[1],
        cut=got[2],gain=got[3],gain_error=abs(got[3]-ex[3]),prob_error=err)
    }
  }
}
r <- do.call(rbind,rows)
cat(sprintf("PASS %d splits, %d leaf settings, max gain error %.6g, max probability error %.6g\n",
            nrow(r)/2,nrow(r),max(r$gain_error),max(r$prob_error)))
cat(R.version.string,"Rcpp",as.character(packageVersion("Rcpp")),"\n")
args <- commandArgs(trailingOnly=TRUE)
if (length(args)) write.csv(r,args[[1]],row.names=FALSE)
