# 1년 운영 재생 데모

배포 주소: https://ai-ops-eight.vercel.app/

`project/replay/results`에 저장된 2025년 재생 결과를 날짜별로 보여 주는 정적 웹 페이지입니다. React, Vite, TypeScript로 만들었고 서버가 없습니다.
**실시간 운영 화면이 아닙니다.** 날씨를 바꿔 보는 예측은 서비스와 같은 식을 브라우저에서 계산합니다.

```bash
cd demo
npm ci
npm run dev
```

`npm test`는 브라우저 계산이 365일의 서버 예측과 같은지, 요약 오차가 날짜별 기록과 맞는지 확인합니다.

재생 결과나 모델을 바꾸면 저장소 루트에서 자료를 다시 만듭니다.

```bash
uv run python demo/scripts/build_data.py
```

## Vercel 배포

저장소를 가져올 때 Root Directory를 `demo`로 지정합니다. 나머지는 기본값(Vite, `npm run build`, `dist`)을 씁니다. 환경 변수는 없습니다.
