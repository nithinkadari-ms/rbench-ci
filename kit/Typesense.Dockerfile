FROM typesense/typesense:31.0.rc31
RUN cp /opt/typesense-server /opt/server
ENTRYPOINT ["/opt/server"]
