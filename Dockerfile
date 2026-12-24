FROM ubuntu:26.04 AS comskipbuild

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /tmp
RUN apt-get -q update &&\
    apt-get install -y autoconf libtool git build-essential pkg-config libargtable2-dev libavformat-dev libswscale-dev libva-dev libva-drm2 libva-x11-2 libvdpau-dev libx11-dev libdrm-dev
RUN git clone https://github.com/double16/Comskip.git --branch feature/audio-stream-selection --single-branch --depth=1
#RUN git clone https://github.com/heitbaum/Comskip.git --branch ticks --single-branch
#RUN git clone https://github.com/erikkaashoek/Comskip.git --branch master --single-branch
#RUN cd Comskip &&\
#    git reset 0b0785b320dc15a3cf497a7ed6731a930debee94 --hard
RUN cd Comskip &&\
    ./autogen.sh &&\
    ./configure --disable-gui &&\
    make -j$(nproc) &&\
    make install
RUN ldd /usr/local/bin/comskip

FROM ubuntu:26.04 AS ccbuild

ENV DEBIAN_FRONTEND=noninteractive
ENV FFMPEG_VERSION=ffmpeg8

WORKDIR /tmp
RUN apt-get -q update &&\
    apt-get install -y autoconf libtool git build-essential rustc cargo libglew-dev libglfw3-dev cmake g++ gcc yasm\
     libcurl4-gnutls-dev tesseract-ocr libtesseract-dev libleptonica-dev clang libclang-dev libleptonica-dev\
     libavformat-dev libavfilter-dev libavdevice-dev
RUN git clone --depth=1 https://github.com/gpac/gpac.git
RUN cd gpac &&\
    ./configure &&\
    make -j$(nproc) &&\
    make install
RUN git clone https://github.com/CCExtractor/ccextractor.git --branch master --single-branch
RUN cd ccextractor &&\
    git reset 2c1c1c6f0602563d2064f2b0c36f13b3c7a09489 --hard
RUN cd ccextractor &&\
    mkdir build &&\
    cd build &&\
    cmake -DWITH_OCR=ON -DWITH_HARDSUBX=ON ../src/ &&\
    make -j$(nproc) &&\
    ./ccextractor --version &&\
    cp ccextractor /usr/local/bin

# torch==2.9.1 and deps require python <=3.12
FROM ubuntu:26.04 AS python3_12builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates wget curl libssl-dev zlib1g-dev libbz2-dev \
    libreadline-dev libsqlite3-dev libffi-dev libncursesw5-dev libgdbm-dev liblzma-dev tk-dev git \
    && rm -rf /var/lib/apt/lists/*

ARG PYTHON_VERSION=3.12.13
ARG PREFIX=/opt/python3.12
RUN mkdir -p /usr/src && cd /usr/src \
    && wget https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz \
    && tar xzf Python-${PYTHON_VERSION}.tgz \
    && cd Python-${PYTHON_VERSION} \
    && ./configure --prefix=${PREFIX} --enable-optimizations --with-ensurepip=install --enable-shared \
    && make -j$(nproc) && make install \
    && rm -rf /usr/src/Python-${PYTHON_VERSION}*

# Install pip packages into the prefix (isolated)
ENV PATH="${PREFIX}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${PREFIX}/lib"
RUN ${PREFIX}/bin/python3.12 -m pip install --upgrade pip setuptools wheel

FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive
ARG SYSTEMCTL_VER=v1.7.1097
ARG WHISPER_MODEL=medium
ENV WHISPER_MODEL=${WHISPER_MODEL}

COPY requirements.txt /usr/local/share/

# mono-* deps line must match Subtitle-Edit version
# mono-devel is required beyond mono-runtime
# hunspell needed for Subtitle-Edit
RUN apt-get -q update && \
    apt-get install -y software-properties-common && \
    apt-get install -qy zsh ffmpeg x264 x265 imagemagick vainfo curl python3 python3-pip python3-dev cron anacron sshfs vim-tiny mkvtoolnix unzip logrotate jq less default-jre rsync \
    libhunspell-dev hunspell-en-us tesseract-ocr-eng libleptonica6 \
    libargtable2-0 libavformat62 libavfilter11 libavdevice62 libsdl1.2debian libglew2.2 libglfw3 libglu1-mesa \
    gfortran libopenblas0 libopenblas-dev cmake \
    ca-certificates libssl3t64 libbz2-1.0 libncurses6 libreadline8t64 libsqlite3-0 libffi8 liblzma5 libgdbm6t64 &&\
    apt-get autoremove -y &&\
    apt-get clean &&\
    rm -rf /var/lib/apt/lists/* &&\
    find /etc/cron.*/* -type f -not -name "*logrotate*" -not -name "*anacron*" -delete &&\
    rm -rf /tmp/*

ARG SUBTITLE_EDIT_VERSION=v5.5.0
RUN mkdir -p /usr/share/subtitle-edit && \
    curl -L "https://github.com/SubtitleEdit/subtitleedit/releases/download/${SUBTITLE_EDIT_VERSION}/SubtitleEdit-Linux-x64.tar.gz" | tar -xz -C /usr/share/subtitle-edit && \
    curl -L "https://github.com/SubtitleEdit/subtitleedit/releases/download/${SUBTITLE_EDIT_VERSION}/SeConv-Linux-x64.tar.gz" | tar -xz -C /usr/share/subtitle-edit && \
    curl -L -o /usr/bin/systemctl https://github.com/gdraheim/docker-systemctl-replacement/raw/${SYSTEMCTL_VER}/files/docker/systemctl3.py &&\
    chmod +x /usr/bin/systemctl &&\
    useradd -g 100 -u 99 plex

# Settings.json is used by seconv. Ensure that the subtitle PNGs are not transparent.
COPY SubtitleEdit-Settings.json /usr/share/subtitle-edit/Settings.json
ADD subtitle-edit /usr/local/bin/

# Copy Python runtime and libs from builder
ARG PREFIX=/opt/python3.12
ENV PATH="${PREFIX}/bin:${PATH}"
COPY --from=python3_12builder ${PREFIX} ${PREFIX}
RUN echo "${PREFIX}/lib" > /etc/ld.so.conf.d/python3.12.conf &&\
    ldconfig

COPY --from=comskipbuild /usr/local/bin/comskip /usr/local/bin

COPY --from=ccbuild /usr/local/lib/libgpac.* /usr/local/lib
COPY --from=ccbuild /usr/local/bin/ccextractor /usr/local/bin

ADD dvrprocess /usr/local/share/dvrprocess/
RUN find /usr/local/share/dvrprocess -name "*.py" -print0 | xargs -r0 python3 -OO -m py_compile
COPY dvrprocess/comskip*.ini dvrprocess/media-hare.defaults.ini dvrprocess/media-hare.ini /etc/
COPY tvshow-summary.sh /etc/cron.daily/tvshow-summary
#COPY comchap-apply.sh /etc/cron.daily/comchap-apply
COPY comtune-apply.sh /etc/cron.daily/comtune-apply
COPY transcode-apply.sh /etc/cron.hourly/transcode-apply
COPY media-errors.sh /etc/cron.daily/media-errors
COPY profanity-filter-apply.sh /etc/cron.daily/profanity-filter-apply
COPY clean-orphaned-files.sh /etc/cron.weekly/clean-orphaned-files
COPY logrotate.conf /etc/logrotate.d/dvr
COPY sendmail-log.sh /usr/sbin/sendmail
COPY healthcheck.sh /usr/bin/
COPY entrypoint.sh /
COPY install-deps.sh /usr/bin/install-deps
COPY hwaccel-drivers.sh /usr/bin/hwaccel-drivers
COPY hwaccel-drivers-wrapper.sh /usr/bin/hwaccel-drivers-wrapper
COPY anacron.cron /etc/cron.d/anacron
COPY auto-upgrade-conf /etc/apt/apt.conf.d/20auto-upgrades
COPY whisper.patch /usr/local/src/
ADD *.service /etc/systemd/system/
RUN chmod 0644 /etc/logrotate.d/dvr &&\
    find /etc/cron* -type f -print0 | xargs -r0 chmod 0755 &&\
    ln -s /usr/local/share/dvrprocess/dvr_post_process.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/profanity_filter.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/profanity-filter-apply.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/profanity-filter-report.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/comchap-apply.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/comchap.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/comtune.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/comcut.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/scene-extract.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/edl_normalize.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/find_need_transcode.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/find_need_comcut.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/find_media_errors.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/transcode-apply.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/smart-comcut.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/tvshow-summary.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/tvshow-suspicious.py /usr/local/bin/ &&\
    ln -s /usr/local/share/dvrprocess/clean_orphaned_files.py /usr/local/bin/ &&\
    chmod +x /usr/local/bin/* /usr/sbin/sendmail /usr/bin/hwaccel-drivers* && \
    ln -s /usr/bin/hwaccel-drivers-wrapper /etc/cron.daily/1hwaccel-drivers &&\
    systemctl enable cron &&\
    systemctl enable localtime &&\
    systemctl enable environment &&\
    systemctl enable install-deps &&\
    systemctl enable hwaccel-drivers &&\
    systemctl disable unattended-upgrades &&\
    cat /etc/zsh/newuser.zshrc.recommended > /root/.zshrc

# RUN quick checks
RUN ldd /usr/local/bin/ccextractor &&\
    ldd /usr/local/bin/comskip

VOLUME ["/usr/local/lib/python3.12", "/var/cache/pip", "/root/.cache"]

CMD [ "/entrypoint.sh" ]

HEALTHCHECK CMD /usr/bin/healthcheck.sh
