@echo off
setlocal

set "version=0.2.0-dev.7"
set /p "pr=Merged release PR number: "
set "tag=v%version%"
set "sha="
set "taggedVersion="
set "resultFile=%TEMP%\holoflow-release-%RANDOM%-%RANDOM%.tmp"

gh pr view "%pr%" --json state,mergeCommit --jq "select(.state == \"MERGED\") | .mergeCommit.oid" > "%resultFile%"
if errorlevel 1 (
    echo Could not find the merged PR commit.
    goto fail
)
set /p "sha="<"%resultFile%"
if not defined sha (
    echo Could not find the merged PR commit.
    goto fail
)

git fetch origin main
if errorlevel 1 (
    echo Could not fetch origin/main.
    goto fail
)

git merge-base --is-ancestor "%sha%" origin/main
if errorlevel 1 (
    echo Release commit is missing from origin/main.
    goto fail
)

git show "%sha%:VERSION" > "%resultFile%"
if errorlevel 1 (
    echo Could not read VERSION from the release commit.
    goto fail
)
set /p "taggedVersion="<"%resultFile%"
if not "%taggedVersion%"=="%version%" (
    echo VERSION does not match %tag%.
    goto fail
)

git tag --force --annotate "%tag%" "%sha%" --message "%tag%"
if errorlevel 1 (
    echo Could not create the local release tag.
    goto fail
)

git push --no-follow-tags origin "refs/tags/%tag%"
if errorlevel 1 (
    echo Could not push the release tag.
    goto fail
)

del /q "%resultFile%" >nul 2>&1
echo Published %tag%.
exit /b 0

:fail
if exist "%resultFile%" del /q "%resultFile%" >nul 2>&1
exit /b 1