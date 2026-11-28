# 부록 B. 수학 기호와 공식 모음 {#appB}

> **한 줄 요약**: 본문 곳곳에 나오는 기호와 핵심 공식을 한곳에 모았습니다. 처음 보는 기호가 나오면 이 부록에서 찾아보세요. 괄호 안 숫자는 자세히 설명한 장입니다.
>
> 난이도: 🟡 (일부 🔴)

## B.1 표기 규약

| 표기 | 의미 | 예 |
|---|---|---|
| $x, \alpha$ (소문자 이탤릭) | 스칼라 | 학습률 $\eta$ |
| $\mathbf{x}$, $\boldsymbol{x}$ (굵은 소문자) | 열벡터 | 입력 $\mathbf{x}\in\mathbb{R}^d$ |
| $\mathbf{W}$, $W$ (대문자) | 행렬 | 가중치 $W\in\mathbb{R}^{d_{out}\times d_{in}}$ |
| $\mathcal{D}$ (필기체) | 집합·분포·데이터셋 | 학습 데이터 $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^N$ |
| `[B, T, D]` | 텐서 모양 | 배치·시퀀스 길이·은닉 차원 |
| $\theta, \phi$ | 모델 파라미터 | $p_\theta(y\mid x)$ |
| $\hat{y}$ | 예측값 | |
| $x^{(i)}$, $x_i$ | $i$번째 표본 또는 성분 | |
| $x_{<t}$ | $t$ 이전 토큰 전체 $x_1,\dots,x_{t-1}$ | 자기회귀 언어모델 |
| $:=$ | 정의 | |
| $\propto$ | 비례 | $p(\theta\mid\mathcal{D})\propto p(\mathcal{D}\mid\theta)p(\theta)$ |
| $\approx$, $\sim$ | 근사, ~분포를 따름 | $z\sim\mathcal{N}(0,I)$ |
| $\mathbb{1}[\cdot]$ | 지시 함수(참이면 1) | |
| $\lVert\cdot\rVert_p$ | $p$-노름 | |
| $\odot$ | 원소별 곱(아다마르 곱) | LSTM 게이트 |
| $\otimes$ | 크로네커 곱·외적 | |
| $\circ$ | 함수 합성 | $f\circ g$ |
| $\operatorname{sg}[\cdot]$ | 기울기 정지(stop-gradient) | VQ-VAE, BYOL |
| $O(\cdot)$ | 점근 복잡도 | 어텐션 $O(T^2 d)$ |

### 그리스 문자

| 문자 | 읽기 | 이 책에서 주로 쓰는 뜻 |
|---|---|---|
| $\alpha$ | 알파 | LoRA 스케일, 학습률, 엔트로피 계수 |
| $\beta$ | 베타 | Adam 감쇠율, DPO 온도, KL 계수, 확산 노이즈 스케줄 |
| $\gamma$ | 감마 | 할인율(강화학습), 정규화 스케일 |
| $\delta$ | 델타 | TD 오차, 섭동, DP 실패 확률 |
| $\epsilon$, $\varepsilon$ | 엡실론 | 아주 작은 수, 노이즈, DP 프라이버시 예산, 적대적 섭동 크기 |
| $\eta$ | 에타 | 학습률 |
| $\theta$ | 세타 | 파라미터 |
| $\lambda$ | 람다 | 정규화 계수, 고윳값, GAE 계수 |
| $\mu,\sigma$ | 뮤, 시그마 | 평균, 표준편차 |
| $\pi$ | 파이 | 정책(강화학습) |
| $\tau$ | 타우 | 온도, 궤적 |
| $\phi,\psi$ | 파이, 프사이 | 보조 네트워크(인코더, 가치 함수) 파라미터 |
| $\Sigma$ | 시그마(대) | 공분산 행렬, 합 |

## B.2 선형대수 (2장)

- **내적**: $\mathbf{a}\cdot\mathbf{b}=\mathbf{a}^\top\mathbf{b}=\sum_i a_ib_i=\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$
- **코사인 유사도**: $\cos(\mathbf{a},\mathbf{b})=\dfrac{\mathbf{a}^\top\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}$
- **노름**: $\lVert\mathbf{x}\rVert_1=\sum|x_i|$, $\lVert\mathbf{x}\rVert_2=\sqrt{\sum x_i^2}$, $\lVert\mathbf{x}\rVert_\infty=\max|x_i|$, 프로베니우스 $\lVert A\rVert_F=\sqrt{\sum_{ij}A_{ij}^2}$
- **행렬 곱**: $(AB)_{ij}=\sum_k A_{ik}B_{kj}$, 비용 $O(mnk)$, FLOPs $\approx 2mnk$
- **전치 규칙**: $(AB)^\top=B^\top A^\top$, $(AB)^{-1}=B^{-1}A^{-1}$
- **대각합**: $\operatorname{tr}(AB)=\operatorname{tr}(BA)$
- **고윳값 분해**: $A\mathbf{v}=\lambda\mathbf{v}$, 대칭 행렬은 $A=Q\Lambda Q^\top$
- **특잇값 분해(SVD)**: $A=U\Sigma V^\top$. 랭크 $r$ 최적 근사는 상위 $r$개 특잇값만 남긴 $A_r$ (에카르트-영 정리). LoRA(37장), PCA(10장)의 기초.
- **랭크**: $\operatorname{rank}(BA)\le\min(\operatorname{rank}B,\operatorname{rank}A)$
- **양의 정부호**: 모든 $\mathbf{x}\ne0$에 대해 $\mathbf{x}^\top A\mathbf{x}>0$
- **회전 행렬(2차원)**: $R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$, RoPE(21장)의 핵심.

## B.3 미분 (4장)

- **연쇄 법칙**: $\dfrac{\partial L}{\partial x}=\dfrac{\partial L}{\partial y}\dfrac{\partial y}{\partial x}$, 벡터형은 야코비안 곱 $\nabla_x L = J^\top\nabla_y L$
- **그래디언트**: $\nabla_\theta L=\left(\frac{\partial L}{\partial\theta_1},\dots,\frac{\partial L}{\partial\theta_n}\right)$
- **헤시안**: $H_{ij}=\dfrac{\partial^2L}{\partial\theta_i\partial\theta_j}$
- **자주 쓰는 행렬 미분**: $\nabla_\mathbf{x}(\mathbf{a}^\top\mathbf{x})=\mathbf{a}$, $\nabla_\mathbf{x}(\mathbf{x}^\top A\mathbf{x})=(A+A^\top)\mathbf{x}$, $\nabla_W \lVert W\mathbf{x}-\mathbf{y}\rVert^2=2(W\mathbf{x}-\mathbf{y})\mathbf{x}^\top$
- **선형층 역전파**: $\mathbf{y}=W\mathbf{x}+\mathbf{b}$ 이면 $\nabla_W L=\boldsymbol{\delta}\mathbf{x}^\top$, $\nabla_\mathbf{x} L=W^\top\boldsymbol{\delta}$, $\nabla_\mathbf{b}L=\boldsymbol\delta$ ($\boldsymbol\delta=\nabla_\mathbf{y}L$)
- **테일러 전개**: $f(\theta+\Delta)\approx f(\theta)+\nabla f^\top\Delta+\tfrac12\Delta^\top H\Delta$

## B.4 확률·통계 (3장)

- **베이즈 정리**: $p(\theta\mid\mathcal D)=\dfrac{p(\mathcal D\mid\theta)\,p(\theta)}{p(\mathcal D)}$
- **기댓값·분산**: $\mathbb E[X]=\sum_x x\,p(x)$, $\operatorname{Var}[X]=\mathbb E[X^2]-\mathbb E[X]^2$
- **정규분포**: $\mathcal N(x;\mu,\sigma^2)=\dfrac1{\sqrt{2\pi\sigma^2}}\exp\!\left(-\dfrac{(x-\mu)^2}{2\sigma^2}\right)$
- **다변량 정규분포**: $\mathcal N(\mathbf x;\boldsymbol\mu,\Sigma)\propto\exp\!\left(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right)$
- **베르누이·범주형**: $p(y)=\pi^y(1-\pi)^{1-y}$, $p(y=k)=\pi_k$
- **최대우도추정(MLE)**: $\hat\theta=\arg\max_\theta\sum_i\log p_\theta(x_i)$
- **최대사후추정(MAP)**: $\hat\theta=\arg\max_\theta\left[\sum_i\log p_\theta(x_i)+\log p(\theta)\right]$ — 가우시안 사전분포는 L2 정규화와 같다.
- **재매개변수화 기법**: $z=\mu+\sigma\odot\epsilon,\ \epsilon\sim\mathcal N(0,I)$ (VAE, 18장)
- **몬테카를로 추정**: $\mathbb E_{p}[f(x)]\approx\frac1N\sum_{i=1}^Nf(x_i),\ x_i\sim p$
- **중요도 샘플링**: $\mathbb E_p[f]=\mathbb E_q\!\left[\frac{p(x)}{q(x)}f(x)\right]$ (PPO 비율, 38장)

## B.5 정보이론 (3장)

| 이름 | 공식 | 쓰임 |
|---|---|---|
| 엔트로피 | $H(p)=-\sum_x p(x)\log p(x)$ | 불확실성, 탐색 보너스 |
| 교차엔트로피 | $H(p,q)=-\sum_x p(x)\log q(x)$ | 분류·언어모델 손실 |
| KL 발산 | $D_{KL}(p\Vert q)=\sum_x p(x)\log\frac{p(x)}{q(x)}=H(p,q)-H(p)\ge0$ | VAE, RLHF KL 페널티, 증류 |
| JS 발산 | $\tfrac12D_{KL}(p\Vert m)+\tfrac12D_{KL}(q\Vert m)$, $m=\tfrac{p+q}2$ | 원조 GAN 목적함수 |
| 상호정보량 | $I(X;Y)=H(X)-H(X\mid Y)$ | 대조학습(InfoNCE 하한) |
| 퍼플렉서티 | $\mathrm{PPL}=\exp\!\left(-\frac1T\sum_t\log p(x_t\mid x_{<t})\right)$ | 언어모델 평가 |
| 비트/바이트 | $\mathrm{BPB}=\dfrac{\text{총 NLL(nats)}}{\ln2\cdot\text{바이트 수}}$ | 토크나이저 독립 평가 |

## B.6 손실 함수

- **평균제곱오차**: $\mathcal L_{MSE}=\frac1N\sum(y_i-\hat y_i)^2$
- **이진 교차엔트로피**: $-[y\log\sigma(z)+(1-y)\log(1-\sigma(z))]$
- **소프트맥스 교차엔트로피**: $-\log\dfrac{e^{z_y}}{\sum_k e^{z_k}}=-z_y+\operatorname{logsumexp}(\mathbf z)$
- **언어모델 손실(다음 토큰 예측)**: $\mathcal L=-\frac1T\sum_{t=1}^T\log p_\theta(x_t\mid x_{<t})$
- **라벨 스무딩**: 정답 분포를 $(1-\varepsilon)\,\mathbf{e}_y+\varepsilon/K$ 로 바꿈
- **힌지 손실(SVM, 8장)**: $\max(0,1-y\,f(x))$
- **InfoNCE(16장, 53장)**: $-\log\dfrac{\exp(s(x,x^+)/\tau)}{\sum_{j}\exp(s(x,x_j)/\tau)}$
- **초점 손실**: $-(1-p_t)^\gamma\log p_t$
- **지식 증류(42장)**: $\mathcal L=(1-\alpha)\,\mathrm{CE}(y,p_s)+\alpha\,\tau^2D_{KL}(p_t^{(\tau)}\Vert p_s^{(\tau)})$

## B.7 활성화·정규화 함수 (13, 17, 22장)

| 함수 | 공식 |
|---|---|
| 시그모이드 | $\sigma(x)=\dfrac1{1+e^{-x}}$, $\sigma'=\sigma(1-\sigma)$ |
| tanh | $\tanh x=\dfrac{e^x-e^{-x}}{e^x+e^{-x}}=2\sigma(2x)-1$ |
| ReLU | $\max(0,x)$ |
| GELU | $x\,\Phi(x)\approx0.5x\left(1+\tanh\!\left[\sqrt{2/\pi}(x+0.044715x^3)\right]\right)$ |
| SiLU(Swish) | $x\,\sigma(x)$ |
| SwiGLU | $\operatorname{SwiGLU}(x)=(\operatorname{SiLU}(xW_1)\odot xW_3)W_2$ |
| 소프트맥스 | $\operatorname{softmax}(\mathbf z)_i=\dfrac{e^{z_i/\tau}}{\sum_je^{z_j/\tau}}$ ($\tau$: 온도) |
| 배치 정규화 | $\hat x=\dfrac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\ y=\gamma\hat x+\beta$ (배치 축 통계) |
| 층 정규화 | 같은 식, 특징 축 통계 |
| RMSNorm | $y=\dfrac{x}{\sqrt{\frac1d\sum_ix_i^2+\epsilon}}\odot\gamma$ |

**초기화**: Xavier/Glorot $\operatorname{Var}(W)=\dfrac{2}{n_{in}+n_{out}}$, He/Kaiming $\operatorname{Var}(W)=\dfrac{2}{n_{in}}$.

## B.8 최적화 (4, 5, 34장)

- **경사하강법**: $\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t)$
- **모멘텀**: $v_{t+1}=\mu v_t+g_t,\ \theta_{t+1}=\theta_t-\eta v_{t+1}$
- **Adam**: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, $\hat m_t=\dfrac{m_t}{1-\beta_1^t}$, $\hat v_t=\dfrac{v_t}{1-\beta_2^t}$, $\theta_{t+1}=\theta_t-\eta\dfrac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$
- **AdamW(분리된 가중치 감쇠)**: 위 갱신에 $-\eta\lambda\theta_t$ 를 따로 더함
- **Lion**: $\theta_{t+1}=\theta_t-\eta\left[\operatorname{sign}(\beta_1m_{t}+(1-\beta_1)g_t)+\lambda\theta_t\right]$, $m_{t+1}=\beta_2m_t+(1-\beta_2)g_t$
- **Muon**: 모멘텀 행렬 $M$을 뉴턴-슐츠 반복으로 직교화한 $\operatorname{Orth}(M)\approx UV^\top$ 방향으로 갱신
- **그래디언트 클리핑**: $g\leftarrow g\cdot\min\!\left(1,\dfrac{c}{\lVert g\rVert}\right)$
- **코사인 스케줄**: $\eta_t=\eta_{min}+\tfrac12(\eta_{max}-\eta_{min})\left(1+\cos\frac{\pi t}{T}\right)$
- **선형 워밍업**: $\eta_t=\eta_{max}\cdot t/T_w\ (t<T_w)$
- **WSD**: 워밍업 → 일정(stable) → 짧은 감쇠(decay)

## B.9 트랜스포머 (20~26장)

- **스케일드 점곱 어텐션**: $\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}+M\right)V$, 인과 마스크 $M_{ij}=-\infty\ (j>i)$
- **멀티헤드**: $\operatorname{MHA}(X)=\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$, $\text{head}_i=\operatorname{Attn}(XW_i^Q,XW_i^K,XW_i^V)$
- **사인 위치 인코딩**: $PE_{(p,2i)}=\sin(p/10000^{2i/d})$, $PE_{(p,2i+1)}=\cos(p/10000^{2i/d})$
- **RoPE**: 차원 쌍 $(2i,2i+1)$을 각도 $p\,\theta_i$ ($\theta_i=10000^{-2i/d}$)만큼 회전. $\langle R_m q, R_n k\rangle$ 가 $m-n$에만 의존
- **ALiBi**: 어텐션 점수에 $-m_h\cdot|i-j|$ 더함
- **Pre-LN 블록**: $h=x+\operatorname{Attn}(\operatorname{Norm}(x))$, $y=h+\operatorname{FFN}(\operatorname{Norm}(h))$
- **파라미터 수(디코더 블록, 편향 무시)**: 어텐션 $4d^2$ + FFN $2d\,d_{ff}$ (SwiGLU는 $3d\,d_{ff}$). $d_{ff}=4d$ 이면 블록당 약 $12d^2$
- **KV 캐시 크기**: $2\times L\times T\times n_{kv}\times d_{head}\times$ 바이트 수 (배치당)
- **MoE 게이팅**: $y=\sum_{i\in\operatorname{TopK}(g(x))}g_i(x)E_i(x)$, $g=\operatorname{softmax}(W_gx)$
- **부하 균형 보조 손실(Switch)**: $\mathcal L_{aux}=\alpha N\sum_{i=1}^Nf_iP_i$

## B.10 스케일링·계산량 (30~34장)

- **학습 FLOPs 근사**: $C\approx6ND$ ($N$: 파라미터, $D$: 토큰). 순전파 $2N$, 역전파 $4N$ FLOPs/토큰
- **Chinchilla 손실 모형**: $L(N,D)=E+\dfrac{A}{N^\alpha}+\dfrac{B}{D^\beta}$. 계산 최적일 때 대략 $D\approx20N$
- **Kaplan 멱법칙**: $L(N)\approx(N_c/N)^{\alpha_N}$
- **MFU**: $\dfrac{\text{실측 처리량}\times6N}{\text{하드웨어 피크 FLOPs}}$
- **μP**: 너비 $\times k$ 시 은닉층 학습률(Adam)을 $1/k$ 로 조정해 하이퍼파라미터 전이

## B.11 강화학습·정렬 (12, 38~41장)

- **반환값**: $G_t=\sum_{k=0}^\infty\gamma^kr_{t+k+1}$
- **벨만 방정식**: $V^\pi(s)=\mathbb E_\pi[r+\gamma V^\pi(s')]$, $Q^*(s,a)=\mathbb E[r+\gamma\max_{a'}Q^*(s',a')]$
- **Q-러닝**: $Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$
- **정책 경사(REINFORCE)**: $\nabla J=\mathbb E\left[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\,(G_t-b)\right]$
- **GAE**: $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$, $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$
- **PPO 클립 목적**: $\mathbb E\left[\min\!\left(\rho_t\hat A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right]$, $\rho_t=\dfrac{\pi_\theta}{\pi_{old}}$
- **브래들리-테리 보상모델**: $p(y_w\succ y_l)=\sigma(r(x,y_w)-r(x,y_l))$
- **RLHF 목적**: $\max_\pi\mathbb E[r(x,y)]-\beta D_{KL}(\pi\Vert\pi_{ref})$
- **DPO**: $\mathcal L=-\log\sigma\!\left(\beta\log\dfrac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\dfrac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)$
- **GRPO 그룹 이점**: $\hat A_i=\dfrac{r_i-\operatorname{mean}(r_{1..G})}{\operatorname{std}(r_{1..G})}$

## B.12 생성 모델 (18, 54장)

- **GAN**: $\min_G\max_D\ \mathbb E[\log D(x)]+\mathbb E[\log(1-D(G(z)))]$
- **VAE ELBO**: $\log p(x)\ge\mathbb E_{q(z|x)}[\log p(x|z)]-D_{KL}(q(z|x)\Vert p(z))$
- **흐름 모델 변수변환**: $\log p_X(x)=\log p_Z(f(x))+\log\left|\det\dfrac{\partial f}{\partial x}\right|$
- **DDPM 전방 과정**: $q(x_t|x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$, $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$
- **DDPM 단순 손실**: $\mathbb E\lVert\epsilon-\epsilon_\theta(x_t,t)\rVert^2$
- **분류기 없는 가이던스**: $\tilde\epsilon=(1+w)\epsilon_\theta(x_t,c)-w\,\epsilon_\theta(x_t,\varnothing)$
- **플로 매칭(직선 경로)**: $x_t=(1-t)x_0+tx_1$, $\mathcal L=\mathbb E\lVert v_\theta(x_t,t)-(x_1-x_0)\rVert^2$

## B.13 평가·보안·프라이버시

- **정밀도·재현율·F1**: $P=\frac{TP}{TP+FP}$, $R=\frac{TP}{TP+FN}$, $F_1=\frac{2PR}{P+R}$
- **pass@k(불편 추정)**: $1-\binom{n-c}{k}\big/\binom nk$
- **ECE(보정 오차)**: $\sum_m\frac{|B_m|}{n}|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)|$
- **엘로 기대 승률**: $E_A=\dfrac1{1+10^{(R_B-R_A)/400}}$
- **FGSM(64장)**: $x'=x+\epsilon\operatorname{sign}(\nabla_xL)$. **PGD**: 반복 후 $\epsilon$-공 위로 투영
- **$(\varepsilon,\delta)$-차분 프라이버시(63장)**: 인접 데이터셋 $D,D'$ 과 모든 $S$ 에 대해 $\Pr[M(D)\in S]\le e^\varepsilon\Pr[M(D')\in S]+\delta$
- **DP-SGD**: 표본별 그래디언트를 $C$ 로 클리핑 후 $\mathcal N(0,\sigma^2C^2I)$ 노이즈 추가
- **자카드 유사도·MinHash(28장)**: $J(A,B)=\frac{|A\cap B|}{|A\cup B|}=\Pr[\min h(A)=\min h(B)]$

## B.14 수치 형식 (32장)

| 형식 | 부호/지수/가수 비트 | 최대값(근사) | 비고 |
|---|---|---|---|
| FP32 | 1/8/23 | $3.4\times10^{38}$ | 기준 |
| TF32 | 1/8/10 | FP32와 같음 | NVIDIA 텐서코어 내부 |
| FP16 | 1/5/10 | 65504 | 손실 스케일링 필요 |
| BF16 | 1/8/7 | $3.4\times10^{38}$ | 지수 범위가 FP32와 같음 |
| FP8 E4M3 | 1/4/3 | 448 | 순전파 주로 |
| FP8 E5M2 | 1/5/2 | 57344 | 그래디언트 주로 |
| MXFP4(E2M1) | 1/2/1 + 블록 공유 스케일 | 6(×스케일) | 32원소 블록 마이크로스케일링 |
| INT8 / INT4 | 정수 | 127 / 7 | 양자화 추론 |

**대칭 양자화**: $q=\operatorname{round}(x/s)$, $s=\max|x|/(2^{b-1}-1)$, 복원 $\hat x=s\,q$.

## B.15 역전파에서 자주 쓰는 미분 결과 (4, 13, 17, 20장)

| 함수 | 순전파 | 미분(역전파) |
|---|---|---|
| 시그모이드 | $\sigma(z)=1/(1+e^{-z})$ | $\sigma'(z)=\sigma(z)(1-\sigma(z))$, 최댓값 $0.25$ |
| tanh | $\tanh z$ | $1-\tanh^2 z$ |
| ReLU | $\max(0,z)$ | $\mathbb 1[z>0]$ |
| 소프트맥스 | $p_i=e^{z_i}/\sum_k e^{z_k}$ | $\partial p_i/\partial z_j = p_i(\delta_{ij}-p_j)$ |
| 소프트맥스+교차엔트로피 | $L=-\log p_y$ | $\partial L/\partial z = \mathbf p - \mathbf e_y$ |
| 시그모이드+이진 교차엔트로피 | $L=-[y\log\sigma+(1-y)\log(1-\sigma)]$ | $\partial L/\partial z=\sigma(z)-y$ |
| 평균제곱오차 | $L=\tfrac1n\lVert\hat{\mathbf y}-\mathbf y\rVert^2$ | $\tfrac2n(\hat{\mathbf y}-\mathbf y)$ |
| 행렬 곱 | $Y=XW$ | $\nabla_X L=(\nabla_Y L)W^\top$, $\nabla_W L=X^\top\nabla_Y L$ |
| 원소별 곱 | $\mathbf y=\mathbf a\odot\mathbf b$ | $\nabla_\mathbf a L=\nabla_\mathbf y L\odot\mathbf b$ |
| log-sum-exp | $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$ | $\nabla_\mathbf z\operatorname{LSE}=\operatorname{softmax}(\mathbf z)$ |

**수치 안정화 공식**: $\operatorname{softmax}(\mathbf z)=\operatorname{softmax}(\mathbf z-\max_k z_k)$, $\operatorname{LSE}(\mathbf z)=m+\log\sum_k e^{z_k-m}$ ($m=\max_k z_k$). 지수의 오버플로를 막는 표준 요령입니다.

## B.16 자주 쓰는 부등식과 근사

- **젠센 부등식**: 볼록 함수 $f$에 대해 $f(\mathbb E[X])\le\mathbb E[f(X)]$. ELBO 유도(18장)와 KL의 비음수성의 근거.
- **KL 비음수**: $D_{KL}(P\Vert Q)\ge0$, 등호는 $P=Q$일 때만. 대칭이 아님에 주의: $D_{KL}(P\Vert Q)\ne D_{KL}(Q\Vert P)$.
- **코시-슈바르츠**: $|\mathbf x^\top\mathbf y|\le\lVert\mathbf x\rVert\lVert\mathbf y\rVert$. 코사인 유사도가 $[-1,1]$에 있는 이유.
- **스털링 근사**: $\log n!\approx n\log n-n$.
- **작은 $x$의 근사**: $\log(1+x)\approx x$, $e^x\approx1+x$, $(1-p)^n\approx e^{-np}$.
- **마르코프·체비쇼프**: $P(X\ge a)\le\mathbb E[X]/a$ ($X\ge0$), $P(|X-\mu|\ge k\sigma)\le1/k^2$.
- **합의 분산**: 독립인 $X_i$에 대해 $\operatorname{Var}(\sum_i X_i)=\sum_i\operatorname{Var}(X_i)$. 어텐션의 $1/\sqrt{d_k}$ 스케일과 초기화 공식의 근거.
- **2의 거듭제곱 어림**: $2^{10}\approx10^3$, $2^{20}\approx10^6$, $2^{30}\approx10^9$, $\log_2 10\approx3.32$.

## B.17 풀이 예제

### 풀이 예제 1: 소프트맥스+교차엔트로피의 기울기

로짓 $\mathbf z=(2,1,0)$, 정답 클래스 $y=0$이라 합시다.

1. 지수: $e^2=7.389$, $e^1=2.718$, $e^0=1$. 합 $=11.107$.
2. 소프트맥스: $\mathbf p=(0.665, 0.245, 0.090)$.
3. 손실: $L=-\log0.665=0.408$.
4. 기울기: $\partial L/\partial\mathbf z=\mathbf p-\mathbf e_0=(0.665-1, 0.245, 0.090)=(-0.335, 0.245, 0.090)$.

기울기 원소의 합은 항상 0입니다($\sum_i p_i - 1 = 0$). 정답 로짓은 올리고 나머지는 확률만큼 내리라는 뜻입니다. 수치 안정화 공식으로 $\mathbf z-\max=(0,-1,-2)$를 써도 $e^0=1, e^{-1}=0.368, e^{-2}=0.135$, 합 $1.503$으로 같은 $\mathbf p$가 나옵니다.

### 풀이 예제 2: 왜 $\sqrt{d_k}$로 나누는가

$\mathbf q,\mathbf k$의 각 원소가 평균 0, 분산 1인 독립 변수라면 $\mathbf q^\top\mathbf k=\sum_{i=1}^{d_k}q_ik_i$의 각 항은 분산 1이고, B.16의 합의 분산에 따라 내적의 분산은 $d_k$입니다. $d_k=64$면 표준편차 8로, 로짓 차이가 커져 소프트맥스가 한 원소에 쏠리고 기울기가 사라집니다. $\sqrt{d_k}=8$로 나누면 분산이 1로 돌아옵니다(20장).

### 풀이 예제 3: KL 발산의 비대칭

$P=(0.5, 0.5)$, $Q=(0.9, 0.1)$(자연로그).

- $D_{KL}(P\Vert Q)=0.5\log\frac{0.5}{0.9}+0.5\log\frac{0.5}{0.1}=0.5(-0.588)+0.5(1.609)=0.511$
- $D_{KL}(Q\Vert P)=0.9\log\frac{0.9}{0.5}+0.1\log\frac{0.1}{0.5}=0.9(0.588)+0.1(-1.609)=0.368$

방향에 따라 값이 다릅니다. $P$가 확률을 두는 곳에 $Q$가 작은 확률을 주면(여기서 두 번째 원소) $D_{KL}(P\Vert Q)$가 크게 벌을 받습니다. RLHF의 KL 벌점(38장)과 증류의 순방향·역방향 KL(44장) 선택이 결과를 바꾸는 이유입니다.

### 풀이 예제 4: 대칭 INT8 양자화

값 $\mathbf x=(0.12,-0.50,0.31)$을 8비트 대칭 양자화합니다. $s=\max|x|/127=0.50/127=0.003937$. $q=\operatorname{round}(x/s)=(\operatorname{round}(30.48),\operatorname{round}(-127),\operatorname{round}(78.74))=(30,-127,79)$. 복원 $\hat x=s\,q=(0.1181,-0.5000,0.3110)$. 최대 오차는 $s/2\approx0.002$를 넘지 않습니다(32·42장).

## B.18 헷갈리기 쉬운 표기

| 혼동 | 이 책의 규칙 |
|---|---|
| $\log$의 밑 | 별도 표기가 없으면 자연로그. 비트 단위 정보량은 $\log_2$로 명시 |
| 벡터의 행·열 | 벡터는 열벡터. 데이터 행렬 $X$는 [표본 수, 특징 수]로 행이 표본 |
| $W\mathbf x$ vs $\mathbf xW$ | 수식은 $W\mathbf x$(열벡터), 코드(PyTorch)는 `x @ W.T`(행이 표본) |
| $\lVert\cdot\rVert$ | 아래 첨자 없으면 L2 노름, 행렬이면 프로베니우스 노름 |
| $\hat y$, $\bar y$, $y^*$ | 각각 예측값, 평균, 최적값(또는 정답) |
| $\theta$ vs $\phi$ | $\theta$는 학습하는 모델, $\phi$는 보조 모델(인코더·보상 모델 등) |
| $\pi$ | 강화학습 장에서는 정책, 그 밖에서는 원주율 |
| $\sigma$ | 시그모이드 함수 또는 표준편차. 문맥으로 구분하며 장 안에서는 하나만 씀 |

## 정리

본문을 읽다가 기호가 막히면 B.1 표와 해당 절을 먼저 확인하세요. 공식의 유도와 직관은 괄호의 장 번호에서 그림과 함께 다룹니다.

## 확인 문제

1. (🟢) 로짓 $(1,1,1)$의 소프트맥스와, 정답이 첫 번째 클래스일 때 교차엔트로피 손실을 구하라.
2. (🟡) $\sigma'(z)$의 최댓값이 0.25라는 사실이 깊은 시그모이드 신경망에서 무엇을 뜻하는지 설명하라.
3. (🟡) $d_k=128$일 때 스케일하지 않은 내적 $\mathbf q^\top\mathbf k$의 표준편차는? (원소는 평균 0, 분산 1, 독립)
4. (🟡) $P=(0.25,0.75)$, $Q=(0.5,0.5)$일 때 $D_{KL}(P\Vert Q)$를 자연로그로 구하라.
5. (🔴) FP16의 최대값 65504와 BF16의 최대값이 크게 다른 이유를 B.14 표의 비트 배분으로 설명하라.

### 풀이

1. 모두 같으므로 $\mathbf p=(1/3,1/3,1/3)$, $L=\log3\approx1.099$. 무작위 초기화된 $C$클래스 분류기의 초기 손실이 약 $\log C$인 이유다.
2. 층마다 기울기에 0.25 이하의 값이 곱해지므로, 10층이면 최대 $0.25^{10}\approx9.5\times10^{-7}$배로 줄어든다(기울기 소실). ReLU와 잔차 연결이 등장한 배경이다(13·17장).
3. 분산 $d_k=128$, 표준편차 $\sqrt{128}\approx11.3$.
4. $0.25\log0.5+0.75\log1.5=0.25(-0.693)+0.75(0.405)=-0.173+0.304=0.131$.
5. 최대값은 지수 비트 수가 정한다. FP16은 지수 5비트(최대 지수 15)라 약 $2^{16}$ 근처가 한계지만, BF16은 FP32와 같은 지수 8비트(최대 지수 127)라 $3.4\times10^{38}$까지 표현한다. 대신 BF16은 가수가 7비트라 유효 자릿수(정밀도)가 FP16(10비트)보다 낮다.

## 참고문헌

- [Goodfellow 2016] Goodfellow, Bengio, Courville. *Deep Learning.* MIT Press.
- [Bishop 2006] Bishop. *Pattern Recognition and Machine Learning.* Springer.
- [Cover 2006] Cover, Thomas. *Elements of Information Theory*, 2nd ed. Wiley.
- [Petersen 2012] Petersen, Pedersen. *The Matrix Cookbook.*
- [Sutton 2018] Sutton, Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- [Vaswani 2017] Vaswani et al. *Attention Is All You Need.* NeurIPS.
- [Hoffmann 2022] Hoffmann et al. *Training Compute-Optimal Large Language Models.* NeurIPS.
- [Rafailov 2023] Rafailov et al. *Direct Preference Optimization.* NeurIPS.
