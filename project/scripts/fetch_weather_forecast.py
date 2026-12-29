"""Open-Meteo 예보를 받아 runtime/weather_forecast.csv에 추가합니다.

긴 기간은 90일씩 나눠 받고 받을 때마다 저장하므로, 중단돼도 다시 실행하면 이어 받습니다.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.daily_features import KST


def main(argv=None):
    today = datetime.now(KST).date().isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=today, help="시작 날짜(KST), 기본 오늘")
    parser.add_argument("--end", default=today, help="종료 날짜(KST), 기본 오늘")
    args = parser.parse_args(argv)
    url = weather.HISTORICAL_URL if args.end < today else weather.LIVE_URL
    total = 0
    for start, end in weather.date_chunks(args.start, args.end):
        if all(weather.lookup(day) for day, _ in weather.date_chunks(start, end, 1)):
            print(f"{start} ~ {end}: 이미 저장됨")
            continue
        points = weather.with_retry(weather.fetch_daily, start, end, url)
        weather.save_live(points)
        total += len(points)
        print(f"{start} ~ {end}: {len(points)}일 저장", flush=True)
    print(f"모두 {total}일 예보 저장: {weather.LIVE_CSV}")


if __name__ == "__main__":
    main()
