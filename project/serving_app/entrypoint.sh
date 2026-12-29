#!/bin/sh
# 볼륨 권한만 root로 맞추고 서버는 일반 사용자로 실행한다.
set -e
if [ "$(id -u)" = 0 ]; then
  # 호스트와 공유하는 업로드 폴더의 소유자로 실행해 호스트 파일의 소유자를 바꾸지 않는다.
  uid=$(stat -c %u data/uploads)
  gid=$(stat -c %g data/uploads)
  if [ "$uid" = 0 ]; then
    uid=1000
    gid=1000
    chown -R "$uid:$gid" data/uploads
  fi
  # 예전 버전이 root로 만든 볼륨도 이어서 쓸 수 있게 한다.
  chown -R "$uid:$gid" runtime logs
  exec setpriv --reuid "$uid" --regid "$gid" --clear-groups "$@"
fi
exec "$@"
